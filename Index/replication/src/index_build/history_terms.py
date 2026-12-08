"""Check an explicitly published share base, including disjoint share classes."""

import re


def documented_share_base(text,expected):
    compact=re.sub(r'[\s,，]','',text)
    if str(int(expected)) in compact:return 'published_total'
    parts=[]
    for kind in ['无限售条件流通股','有限售条件流通股']:
        values=set(re.findall(kind+r'(?:股东)?持股总量(?:为|合计为)(\d+)股',compact))
        if len(values)!=1:return None
        parts.append(int(next(iter(values))))
    if sum(parts)!=int(expected):return None
    return 'published_share_classes:'+ '+'.join(map(str,parts))
