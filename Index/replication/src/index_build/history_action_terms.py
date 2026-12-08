"""Read explicit equations and share-capital identities from issuer documents."""

import re
import unicodedata


NUMBER = r'\d+(?:\.\d+)?'


def ocr_layout_lines(pages):
    """Group OCR word boxes by overlapping vertical baselines, then sort by x."""
    output=[]
    for page in pages:
        rows=[]
        for item in sorted(page['lines'],key=lambda v:min(p[1] for p in v['box'])):
            box=item['box'];y0=min(p[1] for p in box);y1=max(p[1] for p in box)
            center=(y0+y1)/2;height=y1-y0
            target=next((r for r in rows if abs(center-r['center'])<=.5*min(height,r['height'])),None)
            if target is None:
                target=dict(center=center,height=height,items=[]);rows.append(target)
            target['items'].append((min(p[0] for p in box),item['text']))
        output.append('\n'.join('   '.join(t for _,t in sorted(r['items'])) for r in sorted(rows,key=lambda v:v['center'])))
    return '\n\f\n'.join(output)


def normalized(text):
    return re.sub(r'[\s,，]', '', unicodedata.normalize('NFKC', text))


def explicit_additive_reference_terms(text):
    s=normalized(text);output=[]
    pattern=(r'收盘(?:价格|价)-(?P<cash>'+NUMBER+r')(?:元(?:/股)?)?\)'
             r'(?:÷|/)\((?P<den>1(?:\+'+NUMBER+r')+)\)')
    for m in re.finditer(pattern,s):
        denominator=sum(float(v) for v in m['den'].split('+'))
        output.append(dict(cash=float(m['cash']),bonus=denominator-1,
            method='explicit_additive_reference_formula',snippet=m[0]))
    return output


def reform_share_terms(text):
    """Actual floating-A-share ratios; counterfactual equivalences are excluded."""
    s=normalized(text);output=[]
    patterns=[
        r'每(?:持有)?10股(?:流通A?股)?(?:将)?(?:获得|获送|获|送|转增)(?:的)?(?:股票)?(?P<shares>'+NUMBER+r')股',
        r'每10股(?:流通A?股)?(?:获得股票|获得股份|获送股份)(?:为)?(?P<shares>'+NUMBER+r')股',
    ]
    for pattern in patterns:
        for m in re.finditer(pattern,s):
            prefix=s[max(0,m.start()-45):m.start()]
            if any(v in prefix for v in ['相当于','折合','等同于','流通B股','流通H股']):continue
            output.append(dict(cash=0.,bonus=float(m['shares'])/10,
                method='explicit_floating_share_entitlement',snippet=prefix+m[0]))
    return output


def implementation_dates(text):
    s=normalized(text);out=set()
    date=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    patterns=[
        r'(?:复牌(?:日期|日)|新增可流通股(?:票)?上市日|对价(?:股份)?上市(?:流通)?日|到[账帐]日期)[^。；\d]{0,24}'+date,
        date+r'(?:起)?(?:公司A?股)?股票复牌',
    ]
    for pattern in patterns:
        for y,m,d in re.findall(pattern,s):out.add(f'{int(y):04}-{int(m):02}-{int(d):02}')
    return out


def capital_table_terms(text):
    """Use printed total-row before/change/after, requiring its addition identity.

    The reference ratio uses the whole-company share base. It must never be
    represented as the number of new shares received by a floating shareholder.
    """
    lines=unicodedata.normalize('NFKC',text).splitlines();out=[]
    for i,line in enumerate(lines):
        if not re.search(r'股份总额|股份总数|股本总额|股本总数|(?:^|\s)总股本',line):continue
        prefix=''.join(lines[max(0,i-100):i])
        if not any(v in prefix for v in ['改革前','变动前','转增前','变更前','股改前']):continue
        if not any(v in prefix for v in ['改革后','变动后','转增后','变更后','股改后']):continue
        body=re.sub(r'\d+(?:\.\d+)?\s*[%％]', '', line)
        repeated=list(re.finditer(r'股份总额|股份总数|股本总额|股本总数|总股本',body))
        if len(repeated)==2:
            first=re.search(r'\d[\d,]*(?:\.\d+)?',body[repeated[0].end():repeated[1].start()])
            last=re.search(r'\d[\d,]*(?:\.\d+)?',body[repeated[1].end():])
            if first and last:
                before=float(first[0].replace(',',''));after=float(last[0].replace(',',''))
                if before>0 and after>before:
                    out.append(dict(cash=0.,bonus=after/before-1,method='published_total_capital_pair',
                        total_before=before,total_after=after,snippet=line.strip(),is_holder_entitlement=False))
            continue
        numbers=[float(v.replace(',','')) for v in re.findall(r'(?<![\w.])-?\d[\d,]*(?:\.\d+)?',body)]
        if len(numbers)!=3:continue
        before,change,after=numbers
        if before<=0 or after<=0 or change<0:continue
        if abs(before+change-after)>.010001:continue
        out.append(dict(cash=0.,bonus=after/before-1,method='published_total_capital_identity',
            total_before=before,total_change=change,total_after=after,
            snippet=line.strip(),is_holder_entitlement=False))
    return out
