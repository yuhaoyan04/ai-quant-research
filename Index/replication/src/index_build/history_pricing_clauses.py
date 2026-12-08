"""Read numeric issuer pricing formulas; these are not actual holder dividends."""
from decimal import Decimal
import re
import unicodedata

NUMBER=r'\d+(?:\.\d+)?'


def reference_expression_context(text,start):
    # A multi-step equality can have a long symbolic middle expression.
    # Stay in the same sentence rather than borrowing a nearby earlier heading.
    return re.split(r'[。；;!?！？]',text[max(0,start-600):start])[-1]


def published_reference_clauses(text):
    # Circled formula references are variable labels, not numerical constants.
    # NFKC would silently turn (price-①)/(1+②) into (price-1)/(1+2).
    text=re.sub(r'[\u2460-\u2473\u24f5-\u24fe]',lambda m:'§FORMULA_SYMBOL§',text)
    # A page footer between '/' and '(1+...)' is not a numeric denominator.
    # Keep a hard boundary. Only a complete parenthesized numeric denominator
    # immediately after a division operator can cross it below.
    pages=[re.sub(r'\n[ \t]*\d{1,3}[ \t]*\n?\s*$','',p) for p in text.split('\f')]
    s='§PAGE_BREAK§'.join(re.sub(r'\s+','',unicodedata.normalize('NFKC',p)) for p in pages)
    # Rejoin a split Chinese word, never an arithmetic operator or operand.
    s=s.replace('收§PAGE_BREAK§盘价','收盘价')
    s=s.replace('，','').replace(',','').replace('−','-').replace('－','-').replace('﹣','-').replace('‒','-')
    # Only these non-arithmetic issuer annotations can interrupt an equation.
    s=re.sub(r'\(保留[一二三四五六七八九十\d]+位小数(?:最后一位直接截取)?(?:不四舍五入)?\)','',s)
    s=re.sub(r'\(按总股本折算每股现金分红金额不四舍五入\)','',s)
    s=re.sub(r'\(按公司总股本折算的每股(?:现金红利|转增股数)\)','',s)
    # A complete bracketed share denominator may carry its unit outside the
    # bracket. Normalize only fully numeric denominators, never arbitrary text.
    s=re.sub(r'\[(1(?:\+'+NUMBER+r'%?(?:股)?)+)\](?:股)?',r'(\1)',s)
    units=r'(?:元/(?:股|份)|元|/股)'
    prefix=rf'收盘(?:价格|价)(?:-(?:人民币|按总股本折算每股现金红利\()?({NUMBER})(?:{units})?)?'
    denominator=rf'(?:\((1(?:股)?(?:\+{NUMBER}%?(?:股)?)+)\)|({NUMBER})(?![\d.+%(/÷]))'
    zero_new_money=rf'(?:\+\(0[×*]{NUMBER}\)\])?'
    pattern=rf'{prefix}[)\]]?{zero_new_money}(?:÷|/)(?:§PAGE_BREAK§(?=\(1\+))?{denominator}'
    out=[]
    # Some non-differential cash plans explicitly price a differential payout
    # using total cash / post-issuance capital. Keep BOTH the exact quotient
    # and the source's displayed precision; the caller must require one cent
    # tick across all source interpretations before comparing a native quote.
    cash_basis=(r'按照本公司此次现金股利('+NUMBER+r')元除以非公开发行后总股本('
        +NUMBER+r')股\(('+NUMBER+r')元÷('+NUMBER+r')=('+NUMBER+r')元\)计算此次除息参考价')
    for m in re.finditer(cash_basis,s):
        total,capital,total_again,capital_again,displayed=map(Decimal,m.groups())
        if total!=total_again or capital!=capital_again or capital<=0 or total<=0:continue
        exact=total/capital
        # A displayed equality with abbreviated precision must be compatible
        # with rounding or truncation at THAT literal precision, not a chosen
        # tolerance. The exact term remains an independent constraint.
        quantum=Decimal(1).scaleb(displayed.as_tuple().exponent)
        if not displayed<=exact<displayed+quantum:continue
        for value,label in [(exact,'exact_total_cash_divided_by_explicit_post_issue_capital'),(displayed,'source_displayed_total_cash_reference_quotient')]:
            out.append(dict(cash=float(value),bonus=0.,cash_exact_decimal=str(value),bonus_exact_decimal='0',
                method=label,snippet=m[0]))
    for m in re.finditer(pattern,s):
        tail=s[m.end():]
        # A matched denominator is not the end of a formula if more arithmetic
        # follows. Never certify a truncated prefix such as /(1+b)*2.
        continuation=re.sub(r'^[)\]]*','',tail)
        continuation=re.sub(r'^元(?:/(?:股|份))?','',continuation)
        continuation=re.sub(r'^[)\]]*','',continuation)
        if re.match(r'^[+\-×*÷/%]|^(?:万|亿|股)',continuation):continue
        before=reference_expression_context(s,m.start())
        if not any(k in before for k in ['除权','除息','参考价']):continue
        if any(k in before[-35:] for k in ['假设','举例','例如','如果','预计']):continue
        cash=Decimal(m[1] or '0')
        if m[2]:
            parts=[p.removesuffix('股') for p in m[2].split('+')];den=sum((Decimal(p[:-1])/100 if p.endswith('%') else Decimal(p) for p in parts),Decimal(0))
        else:den=Decimal(m[3])
        if den<1:continue
        out.append(dict(cash=float(cash),bonus=float(den-1),cash_exact_decimal=str(cash),bonus_exact_decimal=str(den-1),
            method='entire_explicit_issuer_pricing_equation',snippet=before+m[0]+s[m.end():m.end()+12]))
    # Cash-only equations have no outstanding share term. Do not accept a
    # truncated numerator from a division or rights formula.
    for m in re.finditer(rf'{prefix}\)?(?:{units})?',s):
        if m[1] is None:continue
        before=reference_expression_context(s,m.start())
        if not any(k in before for k in ['除权','除息','参考价']):continue
        if any(k in before[-35:] for k in ['假设','举例','例如','如果','预计']):continue
        tail=s[m.end():]
        # A printed per-share price followed by a new numbered section is a
        # complete cash equation. Do not erase a page boundary before '/'.
        if re.search(r'元/(?:股|份)$',m[0]) and re.match(r'^§PAGE_BREAK§[一二三四五六七八九十]+[、.]',tail):
            tail=tail.removeprefix('§PAGE_BREAK§')
        # A cash numerator followed by any arithmetic is not a complete cash
        # equation. Currency units or the next Chinese section are permitted.
        if re.match(r'^[)\]]*(?:元(?:/股)?)?[)\]]*[+\-×*÷/]',tail):continue
        if re.match(r'^(?:再)?除以',tail):continue
        if re.match(r'^(?:股|万|亿|%)',tail):continue
        if tail and not re.match(r'^(?:[。;；=]|[\u4e00-\u9fff])',tail):continue
        out.append(dict(cash=float(Decimal(m[1])),bonus=0.,cash_exact_decimal=str(Decimal(m[1])),bonus_exact_decimal='0',
            method='entire_cash_only_issuer_pricing_equation',snippet=before+m[0]))
    return out
