"""Verify title-only corrections by identity and whole-document equivalence."""
import hashlib
import re
import unicodedata
from datetime import date


def compact(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))


def title_only_result_correction(original, updated, memo, instrument_id):
    def identity(text):
        first = text.split('\f', 1)[0]
        s = compact(first)
        code = re.search(r'(?:证券|股票)代码[:：]?(\d{6})(?!\d)', s)
        number = re.search(r'公告编号[:：]?(\d{4}-\d+)', s)
        names = {compact(line) for line in first.splitlines()
                 if re.fullmatch(r'[A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司', compact(line))}
        if not code or code[1] != instrument_id[3:] or not number or len(names) != 1:
            raise ValueError('Missing exact code, legal entity or notice number')
        return next(iter(names)), number[1]
    old_name, old_number = identity(original)
    new_name, new_number = identity(updated)
    memo_name, memo_number = identity(memo)
    if len({old_name, new_name, memo_name}) != 1 or len({old_number, new_number, memo_number}) != 3:
        raise ValueError('Correction identities or document versions differ')
    s = compact(memo)
    before = re.findall(r'原披露公告名称[:：]([^。]+)。', s)
    after = re.findall(r'更正后为[:：]([^。]+)。', s)
    if (before != ['配股提示性公告'] or after != ['配股发行结果公告'] or
            '除公告名称外该公告其他内容不变' not in s.replace('，', '').replace(',', '')):
        raise ValueError('Not an explicit title-only result correction')
    cited = re.findall(r'披露了(\d{4}-\d+)号《([^》]+)》', s)
    replacement = re.findall(r'更正后的(\d{4}-\d+)号《([^》]+)》全文刊登在', s)
    if cited != [(old_number, before[0])] or replacement != [(new_number, after[0])]:
        raise ValueError('Memo does not bind these exact old and new versions')
    day = r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    old_days = re.findall(r'于' + day + r'在', s)
    new_days = re.findall(r'全文刊登在' + day, s)
    if len(old_days) != 1 or len(new_days) != 1:
        raise ValueError('Original and corrected publication dates are not explicit')
    old_date = date(*map(int, old_days[0])).isoformat()
    new_date = date(*map(int, new_days[0])).isoformat()
    if not old_date < new_date < '2025-01-01':
        raise ValueError('Not a pre-2025 later title correction')
    old, new = compact(original), compact(updated)
    if old.count(before[0]) != 1 or new.count(after[0]) != 1:
        raise ValueError('Title replacement is not unique')
    rewritten = old.replace('公告编号:' + old_number, '公告编号:' + new_number, 1)
    rewritten = rewritten.replace(before[0], after[0], 1)
    if rewritten != new:
        raise ValueError('Content beyond the stated header number and title changed')
    return dict(issuer_legal_name=old_name, original_notice_number=old_number,
                updated_notice_number=new_number, correction_notice_number=memo_number,
                original_fact_publication_date=old_date, corrected_document_publication_date=new_date,
                explicit_title_only_correction_verified=True, whole_remaining_body_identical=True,
                equivalent_body_sha256=hashlib.sha256(new.encode()).hexdigest(),
                original_cancelled_version_not_controlling=True,
                contemporaneous_download_receipt_proved=False, formal_trading_admission=False)
