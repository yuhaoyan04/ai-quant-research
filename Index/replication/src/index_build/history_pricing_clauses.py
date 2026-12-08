"""Read numeric issuer pricing formulas; these are not actual holder dividends."""
from decimal import Decimal
import re
import unicodedata

NUMBER=r'\d+(?:\.\d+)?'


def published_reference_clauses(text):
    # A page footer between '/' and '(1+...)' is not a numeric denominator.
    # Keep a hard boundary; incomplete formulas can be recovered from a second
    # text extraction, never by joining arbitrary numbers across pages.
    pages=[re.sub(r'\n[ \t]*\d{1,3}[ \t]*\n?\s*$','',p) for p in text.split('\f')]
    s='§PAGE_BREAK§'.join(re.sub(r'\s+','',unicodedata.normalize('NFKC',p)) for p in pages)
    s=s.replace('，','').replace(',','').replace('−','-').replace('－','-').replace('﹣','-')
    prefix=rf'收盘(?:价格|价)(?:-({NUMBER})(?:元/股|元)?)?'
    denominator=rf'(?:\((1(?:\+{NUMBER}%?)+)\)|({NUMBER})(?![\d.+%(/÷]))'
    pattern=rf'{prefix}\)?(?:÷|/){denominator}'
    out=[]
    for m in re.finditer(pattern,s):
        before=s[max(0,m.start()-90):m.start()]
        if not any(k in before for k in ['除权','除息','参考价']):continue
        if any(k in before[-35:] for k in ['假设','举例','例如']):continue
        cash=Decimal(m[1] or '0')
        if m[2]:
            parts=m[2].split('+');den=sum((Decimal(p[:-1])/100 if p.endswith('%') else Decimal(p) for p in parts),Decimal(0))
        else:den=Decimal(m[3])
        if den<1:continue
        out.append(dict(cash=float(cash),bonus=float(den-1),method='entire_explicit_issuer_pricing_equation',snippet=before+m[0]+s[m.end():m.end()+12]))
    # Cash-only equations have no outstanding share term. Do not accept a
    # truncated numerator from a division or rights formula.
    for m in re.finditer(rf'{prefix}\)?(?=[。;；]|元/股[。;；])',s):
        if m[1] is None:continue
        before=s[max(0,m.start()-90):m.start()]
        if not any(k in before for k in ['除权','除息','参考价']):continue
        if any(k in before[-35:] for k in ['假设','举例','例如']):continue
        out.append(dict(cash=float(Decimal(m[1])),bonus=0.,method='entire_cash_only_issuer_pricing_equation',snippet=before+m[0]))
    return out
