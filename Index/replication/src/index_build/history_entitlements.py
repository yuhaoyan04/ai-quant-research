"""Actual shareholder entitlements, kept separate from market reference resets."""
import re
from decimal import Decimal
import unicodedata
import numpy as np

N=r'\d+(?:\.\d+)?'


def shareholder_total_return(previous_close,close,*,bonus=0.,cash=0.,subscribed_rights=0.,subscription_price=0.):
    """Gross wealth return; cash is an ex-date receivable, not available cash.

    Rights are included only if explicitly subscribed. A company's capital issue
    to creditors or other investors must never be passed as this holder's bonus.
    """
    x=np.array([previous_close,close,bonus,cash,subscribed_rights,subscription_price],float)
    if not np.isfinite(x).all() or min(x[:2])<=0 or min(x[2:])<0:raise ValueError('Invalid actual-holder terms')
    return ((1+bonus+subscribed_rights)*close+cash-subscribed_rights*subscription_price)/previous_close-1


def floating_reform_share_terms(text):
    """Collect literal floating-A-share ratios without fitting a quoted price."""
    s=re.sub(r'[\s,，]','',unicodedata.normalize('NFKC',text));out=[]
    # Keep sentence boundaries so a counterfactual elsewhere cannot invalidate
    # a genuine declaration or turn an equivalence into received shares.
    for clause in re.split(r'[。；\n]',s):
        if not any(v in clause for v in ['流通股','流通A股','社会公众股']):continue
        if any(v in clause for v in ['流通B股','流通H股']):continue
        for m in re.finditer(r'每(?:持有)?10股(?:流通A?股)?(?P<body>.{0,45}?)(?P<n>'+N+r')股',clause):
            before=clause[:m.start()];body=m['body']
            if any(v in before[-28:] for v in ['相当于','折合','等同于','折算为']):continue
            if not any(v in body for v in ['获得','获送','转增','送股','获']):continue
            if any(v in body for v in ['现金','元','相当于']):continue
            value=float(Decimal(m['n'])/Decimal(10))
            if not 0<value<20:continue
            out.append(dict(bonus=value,method='literal_floating_A_holder_share_ratio',snippet=clause[max(0,m.start()-28):m.end()+24],
                printed_per_ten=m['n'],printed_decimal_places=max(0,-Decimal(m['n']).as_tuple().exponent),
                approximate_phrase='约' in m['body'],
                company_total_capital_is_not_holder_bonus=True))
    distinct={round(v['bonus'],12) for v in out}
    return dict(terms=out,unambiguous_bonus=out[0]['bonus'] if len(distinct)==1 else None,
        ambiguity=len(distinct)>1,cash_and_payment_dates_require_separate_checks=True)


def original_holder_stock_exclusions(text):
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text));out=[]
    for m in re.finditer(r'(?:本次)?(?:资本公积金)?转增(?:形成|的|取得)?(?:的)?(?:[\d,.，]+股)?(?:股票|股份)[^。；]{0,22}不向(?:公司)?(?:全体)?原(?:有)?(?:股东|出资人)(?:进行)?分配',s):
        before=s[max(0,m.start()-25):m.start()]
        clause=re.split('[。；]',s[:m.start()])[-1]
        if any(v in before for v in ['拟','草案','假设','并非','不是']) or any(v in clause for v in ['若','如果']):continue
        out.append(dict(bonus_to_original_holder=0.,method='explicit_original_holder_stock_exclusion',snippet=m[0],
            cash_and_payment_dates_require_separate_checks=True,original_net_share_position_certified=False))
    for m in re.finditer(r'向原股东分配导致(?:流通)?股份?增加数为0(?:\.0+)?股',s):
        before=re.split('[。；]',s[:m.start()])[-1]
        if any(v in before for v in ['如果','假设','若']):continue
        out.append(dict(bonus_to_original_holder=0.,method='explicit_original_holder_new_share_count_zero_parameter',snippet=m[0],
            cash_and_payment_dates_require_separate_checks=True,original_net_share_position_certified=False))
    return out


def current_reform_summary(text):
    """Read a notice's current-plan summary, adding explicit parallel components.

    The summary stays separate from body matches: historical distributions,
    reform-equivalent consideration and aggregate company capital are not owned
    shares. This is share-field evidence only, never a full account admission.
    """
    s=re.sub(r'[\s,，]','',unicodedata.normalize('NFKC',text))
    marker=re.search(r'重要(?:内容)?提示[:：]',s[:2200])
    if not marker or '股权分置改革' not in s[:2200]:return None
    tail=s[marker.end():marker.end()+1800]
    boundary=re.search(r'一[、.]|(?:股权分置改革方案)?实施(?:A股)?股权登记日(?:为|是|[:：])|复牌日[:：]',tail)
    summary=tail[:boundary.start()] if boundary else tail
    if not any(v in summary for v in ['方案为','方案:','方案实施为']):return None
    totals=[];evidence=[];typed_components=[]
    for clause in re.split('[。；]',summary):
        if not any(v in clause for v in ['流通股','流通A股','社会公众股']):continue
        if any(v in clause for v in ['原方案','调整前','原对价','修改前','方案一','方案二','或者']):return None
        actual=re.split('相当于|折合|等同于|折算为',clause,maxsplit=1)[0]
        matches=list(re.finditer(r'每(?:持有)?10股(?:流通A?股)?(?P<body>.{0,90}?)(?P<n>'+N+r')股',actual))
        parts=[]
        for i,m in enumerate(matches):
            if not any(v in m['body'] for v in ['获得','获送','转增','送股','送出','获']):continue
            if any(v in m['body'] for v in ['现金','元']):continue
            parts.append(float(Decimal(m['n'])/10))
            end=matches[i+1].start() if i+1<len(matches) else len(actual)
            # "每10股获得1股股份，同时获得4股转增股份" shares one base.
            after=actual[m.end():end]
            extras=list(re.finditer(r'(?:同时|并|和|及)(?:资本公积金)?(?:定向)?(?:获得|获送|转增|送出)(?P<n>'+N+r')股(?:转增|送股|股份)',after))
            for extra in extras:
                parts.append(float(Decimal(extra['n'])/10))
            unparsed=after
            for extra in reversed(extras):unparsed=unparsed[:extra.start()]+unparsed[extra.end():]
            if re.search(r'(?:同时|并|和|及|另)[^。；]{0,25}'+N+r'股',unparsed):return None
        if parts:
            totals.append(sum(parts));evidence.append(actual)
            # Separately numbered current-plan paragraphs can share the same
            # public-holder base: e.g. controller pays 1 share AND the issuer
            # transfers 1.8 shares from reserves per ten existing shares.
            # Distinct literal component roles are required; never sum two
            # alternative ratios or a restated aggregate.
            kind=None
            if len(parts)==1 and len(matches)==1:
                body=matches[0]['body']
                if '转增' in body and '支付' not in body:kind='reserve_transfer'
                elif '支付' in body and '转增' not in body:kind='nontradable_holder_share_payment'
            typed_components.append((kind,parts[0] if len(parts)==1 else None))
    aggregate=re.search(r'本方案实施完毕后[^。；]{0,110}?流通股股东每10股增加('+N+r')股',summary)
    if aggregate:
        total=float(Decimal(aggregate[1])/10)
        if not totals or abs(sum(totals)-total)>1e-10:return None
        return dict(actual_bonus=total,component_totals=totals,snippets=evidence,summary=summary,
            method='explicit_current_holder_total_crosschecked_against_parallel_components',cash_and_delivery_terms_still_require_verification=True)
    unique={round(v,12) for v in totals}
    if len(unique)>1 and typed_components and all(k is not None for k,v in typed_components):
        by_kind={k:{round(v,12) for key,v in typed_components if key==k} for k,v in typed_components}
        if len(by_kind)>1 and all(len(v)==1 for v in by_kind.values()):
            components={k:next(iter(v)) for k,v in by_kind.items()}
            return dict(actual_bonus=sum(components.values()),component_totals=totals,typed_component_ratios=components,
                snippets=evidence,summary=summary,method='distinct_current_public_holder_transfer_and_reserve_components',
                cash_and_delivery_terms_still_require_verification=True)
    if len(unique)!=1:return None
    return dict(actual_bonus=next(iter(unique)),component_totals=totals,
        snippets=evidence,summary=summary,method='current_plan_summary_parallel_share_components',
        cash_and_delivery_terms_still_require_verification=True)
