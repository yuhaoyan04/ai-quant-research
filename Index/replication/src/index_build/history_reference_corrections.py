"""Bind literal before/after reference-price corrections to the exact original."""
import hashlib
from datetime import date
import re
import unicodedata
from .history_primary_levels import explicit_reference_levels, source_levels_at_tick


def compact(text):return re.sub(r'\s+','',unicodedata.normalize('NFKC',text))


def reference_price_correction(original, memo, instrument_id):
    def identity(text):
        first=text.split('\f',1)[0]
        code=re.search(r'(?:证券|股票)代码[:：]?(\d{6})',compact(first))
        names={compact(line) for line in first.splitlines() if re.fullmatch(r'[A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司',compact(line))}
        number=re.search(r'公告编号[:：]?(\d{4}-\d+)',compact(first))
        if not code or code[1]!=instrument_id[3:] or len(names)!=1 or not number:
            raise ValueError('Missing exact issuer code, full entity or announcement number')
        return next(iter(names)),number[1]
    original_name,number=identity(original);memo_name,_=identity(memo)
    if original_name!=memo_name:raise ValueError('Correction belongs to another legal entity')
    s=compact(memo);body=compact(original)
    cited=re.findall(r'《([^》]+)》\(公告编号[:：]?(\d{4}-\d+)\)',s)
    if len(cited)!=1 or cited[0][1]!=number or cited[0][0] not in compact(original.split('\f',1)[0]):
        raise ValueError('Correction does not cite this exact original title and notice number')
    if '其他内容不变' not in s:raise ValueError('Correction is not a complete isolated field replacement')
    before=re.findall(r'原文[:：][“"](.*?)[”"]',s)
    after=re.findall(r'更正后[:：][“"](.*?)[”"]',s)
    if len(before)!=1 or len(after)!=1 or before[0] not in body:
        raise ValueError('Literal correction pair does not match the actual original')
    old=source_levels_at_tick(explicit_reference_levels(before[0]));new=source_levels_at_tick(explicit_reference_levels(after[0]))
    if len(old)!=1 or len(new)!=1 or old==new:
        raise ValueError('Not a unique before/after quoted reference replacement')
    dates=re.findall(r'(20\d{2})年(\d{1,2})月(\d{1,2})日[,，]?公司在',s)
    if len(dates)!=1:raise ValueError('Original publication date not explicitly cited')
    original_date=date(*map(int,dates[0])).isoformat()
    return dict(original_notice_number=number,original_publication_date=original_date,
        issuer_legal_name=original_name,old_reference_tick=old[0],corrected_reference_tick=new[0],
        exact_original_identity_and_literal_clause_verified=True,
        original_clause_sha256=hashlib.sha256(before[0].encode()).hexdigest(),
        corrected_clause_sha256=hashlib.sha256(after[0].encode()).hexdigest(),
        original_statement_retained=True,native_price_used_to_select_correction=False)
