"""Decode an allowlisted historical branch while skipping quote metadata bytes."""

import json
import re


def selected_json_slice(payload,path):
    """Only keys on the requested path and the selected value are decoded."""
    raw=payload.decode('utf-8-sig') if isinstance(payload,bytes) else payload
    start=raw.find('{')
    if start<0:raise ValueError('No JSON object')
    decoder=json.JSONDecoder()
    def ws(i):
        while i<len(raw) and raw[i].isspace():i+=1
        return i
    def string_end(i):
        i+=1
        while i<len(raw):
            if raw[i]=='\\':i+=2;continue
            if raw[i]=='"':return i+1
            i+=1
        raise ValueError('Unterminated JSON string')
    def skip(i):
        i=ws(i)
        if raw[i]=='"':return string_end(i)
        if raw[i] in '[{':
            stack=[raw[i]];i+=1
            while stack and i<len(raw):
                if raw[i]=='"':i=string_end(i);continue
                if raw[i] in '[{':stack.append(raw[i])
                elif raw[i] in ']}':
                    expected='[' if raw[i]==']' else '{'
                    if stack.pop()!=expected:raise ValueError('Mismatched JSON delimiters')
                i+=1
            if stack:raise ValueError('Truncated JSON branch')
            return i
        end=re.search(r'[,}\]\s]',raw[i:])
        return i+end.start() if end else len(raw)
    def select(i,remaining):
        i=ws(i)
        if not remaining:
            end=skip(i)
            return raw[i:end]
        if raw[i]!='{':raise ValueError('Expected object on selected JSON path')
        i=ws(i+1);seen=set();chosen=None
        while i<len(raw) and raw[i]!='}':
            if raw[i]!='"':raise ValueError('Expected JSON object key')
            key,end=decoder.raw_decode(raw,i)
            if key in seen:raise ValueError('Duplicate JSON object key')
            seen.add(key);i=ws(end)
            if raw[i]!=':':raise ValueError('Expected colon')
            i=ws(i+1)
            if key==remaining[0]:chosen=i
            i=ws(skip(i))
            if raw[i]==',':i=ws(i+1)
            elif raw[i]!='}':raise ValueError('Expected comma')
        if chosen is not None:return select(chosen,remaining[1:])
        raise KeyError('/'.join(path))
    return select(start,list(path))


def selected_json_value(payload,path):
    return json.loads(selected_json_slice(payload,path))


def bounded_historical_rows(payload,path,start,end):
    """Inspect each row's date before decoding any price; trim lower overfetch."""
    if not '2006-01-01'<=start<=end<'2025-01-01':raise ValueError('Pre-2025 historical request required')
    return _bounded_rows(payload,path,start,end)


def authorized_quality_historical_rows(payload,path,start,end,authorization):
    """Separate market-only permission; the default pre2025 guard stays closed."""
    a=authorization
    if (a.get('scope')!='isolated_data_quality_only' or
        a.get('user_authorization')!='允许隔离数据质检，保持策略测试封存' or
        a.get('strategy_test_state')!='SEALED' or
        any(a.get(k) is not False for k in ['model_fitting_enabled','model_selection_enabled','strategy_returns_enabled','training_labels_enabled'])):
        raise ValueError('Explicit isolated market-quality authorization required')
    if not a['start_inclusive']<=start<=end<a['end_exclusive']:
        raise ValueError('Outside authorized quality dates')
    return _bounded_rows(payload,path,start,end)


def _bounded_rows(payload,path,start,end):
    raw=selected_json_slice(payload,path);decoder=json.JSONDecoder();i=0;out=[];skipped=0
    def ws(pos):
        while pos<len(raw) and raw[pos].isspace():pos+=1
        return pos
    i=ws(i)
    if raw[i]!='[':raise ValueError('Historical branch must be an array')
    i=ws(i+1)
    while i<len(raw) and raw[i]!=']':
        if raw[i]!='[':raise ValueError('Historical row must be an array')
        begin=i;day,_=decoder.raw_decode(raw,ws(i+1))
        if not isinstance(day,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',day):raise ValueError('Invalid historical date key')
        if day>end:raise ValueError('Upper historical boundary violated before price decoding')
        stack=1;i+=1
        while stack and i<len(raw):
            if raw[i]=='"':
                i+=1
                while i<len(raw):
                    if raw[i]=='\\':i+=2;continue
                    if raw[i]=='"':i+=1;break
                    i+=1
                continue
            if raw[i]=='[':stack+=1
            elif raw[i]==']':stack-=1
            i+=1
        if stack:raise ValueError('Truncated historical row')
        if day>=start:out.append(json.loads(raw[begin:i]))
        else:skipped+=1
        i=ws(i)
        if raw[i]==',':i=ws(i+1)
        elif raw[i]!=']':raise ValueError('Invalid historical array separator')
    return out,dict(lower_boundary_rows_skipped_without_price_decoding=skipped,
                    unselected_metadata_decoded=False,decoded_reserved_market_rows=sum(r[0]>='2025-01-01' for r in out))
