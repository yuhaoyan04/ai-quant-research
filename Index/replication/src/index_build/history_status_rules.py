"""Resolve a halt-day/date conflict using a historical rule and issuer schedule.

No price, local ST flag, calendar inference, or present-day rule is an input.
This is a retrospective date interpretation, not a historical receipt.
"""
import re
import unicodedata
from datetime import date


def compact(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))


def later_issuer_implementation_date(original, later, instrument_id, notice_date, later_date, conflicting_date):
    def identity(text):
        page = text.split('\f', 1)[0]
        code = re.search(r'(?:证券|股票)代码[:：]?(\d{6})', compact(page))
        names = {compact(line) for line in page.splitlines()
                 if re.fullmatch(r'[A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司', compact(line))}
        if not code or code[1] != instrument_id[3:] or len(names) != 1:
            raise ValueError('Missing exact issuer code and unique full legal entity')
        return next(iter(names))
    if identity(original) != identity(later):
        raise ValueError('Later original belongs to another legal entity')
    full = r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    s, previous = compact(later), compact(original)
    if '关于公司股票被实施其他风险警示相关事项的进展公告' not in s:
        raise ValueError('Not an actual issuer implementation progress original')
    dates = {date(*map(int, m.groups())).isoformat() for m in re.finditer(
        r'公司股票(?:交易)?于' + full + r'起被实施其他风险警示', s)}
    if len(dates) != 1:
        raise ValueError('No unique literal past issuer implementation date')
    effective = next(iter(dates))
    if not notice_date <= conflicting_date < effective < later_date < '2025-01-01':
        raise ValueError('Issuer retrospective date timeline does not match this event')
    y,m,d = map(int, effective.split('-'))
    literal = rf'{y}年0?{m}月0?{d}日'
    if not re.search(literal + r'(?:起|开市起|复牌之日起[,，]?[^。;；\d]{0,45})(?:实施|对公司股票交易实施)其他风险警示', previous):
        raise ValueError('Later date not stated as operative implementation in the original')
    resumed = bool(re.search(literal + r'(?:\((?:星期|周)[一二三四五六日天]\))?(?:开市起|起)?复牌', previous))
    # SSE's standard suspension table explicitly labels these three date roles.
    table_dates = re.findall(re.escape(instrument_id[3:]) + r'[^\d]{1,35}A股停牌'
        r'(20\d{2}/\d{1,2}/\d{1,2})全天(20\d{2}/\d{1,2}/\d{1,2})(20\d{2}/\d{1,2}/\d{1,2})', compact(original.split('\f',1)[0]))
    for start, end, resume in table_dates:
        values = [date(*map(int, v.split('/'))).isoformat() for v in [start,end,resume]]
        if all(v in previous for v in ['停牌起始日','停牌终止日','复牌日']) and values == [conflicting_date,conflicting_date,effective]:
            resumed = True
    if not resumed:
        raise ValueError('Original lacks matching dated resumption')
    y,m,d = map(int, conflicting_date.split('-'))
    if not re.search(rf'{y}年0?{m}月0?{d}日停牌[1一]天', previous):
        raise ValueError('Conflicting original date is not the explicit one-day halt')
    return dict(effective_date=effective, is_st=1, exact_legal_identity_bridge_verified=True,
                explicit_later_issuer_past_implementation_verified=True,
                explicit_original_issuer_schedule_corroborated=True,
                native_flag_used_to_choose_official_date=False)


def rule_based_implementation_date(issuer_text, rule_text, instrument_id,
                                   notice_date, conflicting_date, rule, transition_text=None):
    first = compact(issuer_text.split('\f', 1)[0])
    code = re.search(r'(?:证券|股票)代码[:：]?(\d{6})', first)
    if not code or code[1] != instrument_id[3:]:
        raise ValueError('Original issuer first-page code mismatch')
    s = compact(issuer_text)
    if any(v in first for v in ['可能被实施', '申请实施', '申请撤销']):
        raise ValueError('Forecast or application is not implementation')
    if instrument_id[:2] != rule['exchange']:
        raise ValueError('Rule belongs to another exchange')
    chinext = instrument_id.startswith('sz.30')
    if (rule['board'] == 'chinext') != chinext:
        raise ValueError('Rule belongs to another listing board')
    r = compact(rule_text)
    if rule['edition_heading'] not in r[:1200]:
        raise ValueError('Historical rule edition heading not verified')
    if any(phrase not in r[:1200] for phrase in rule.get('required_edition_phrases', [])):
        raise ValueError('Historical revision identity not verified')
    # Strip page-number decorations only, never substantive rule words.
    r = re.sub(r'[—－]\d+[—－]', '', r)
    clause, following = rule['clause'], rule['following_clause']
    passages = re.findall(re.escape(clause) + r'(上市公司.*?)' + re.escape(following), r)
    if len(passages) != 1:
        raise ValueError('Historical implementation clause is not unique')
    passage = passages[0]
    for phrase in rule['required_rule_phrases']:
        if phrase not in passage:
            raise ValueError('Rule does not establish this implementation clock')
    for phrase in rule['required_issuer_phrases']:
        if phrase not in s:
            raise ValueError('Issuer does not invoke the applicable risk category')
    status_word = rule['risk_category']
    if status_word not in passage or status_word not in s:
        raise ValueError('Historical rule and issuer warning categories differ')
    full = r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    weekday = r'(?:\((?:星期|周)[一二三四五六日天]\))?'
    resume_pattern = full + weekday + r'(?:开始起|开市起|起|开市)?复牌'
    resume_dates = {date(*map(int, m.groups())).isoformat()
                    for m in re.finditer(resume_pattern, s)}
    if len(resume_dates) != 1:
        raise ValueError('Issuer has no unique unconditional dated resumption')
    effective = next(iter(resume_dates))
    halt_pattern = full + weekday + r'(?:开市起|起)?停牌(?:[一1](?:个交易日|天))'
    halt_dates = {date(*map(int, m.groups())).isoformat()
                  for m in re.finditer(halt_pattern, s)}
    if halt_dates != {conflicting_date}:
        raise ValueError('Conflicting implementation date is not the explicit one-day halt')
    regular_period = rule['valid_from'] <= notice_date <= effective < rule['valid_until']
    transition = (rule['board'] == 'chinext' and status_word == '退市风险警示'
        and rule['valid_from'] <= notice_date < rule['valid_until'] == effective
        and '2023年度' in s and transition_text is not None
        and '2024年4月30日' in compact(transition_text)
        and '上市公司在2023年年度报告披露后继续按照原规则第十章第三节实施、撤销退市风险警示或者实施终止上市' in compact(transition_text))
    if not (regular_period or transition):
        raise ValueError('Wrong historical rule period; transition evidence required')
    distance = (date.fromisoformat(effective) - date.fromisoformat(conflicting_date)).days
    if not 0 < distance <= 5:
        raise ValueError('Schedule does not describe a one-session halt')
    # A declared warning at the actual dated resumption must ALSO be present.
    # A general halt alone never establishes a risk state or effective date.
    y, m, d = map(int, effective.split('-'))
    literal = rf'{y}年0?{m}月0?{d}日'
    operative = re.findall(literal + r'[^。;；]{0,100}(?:实施|实行)[^。;；]{0,20}' + re.escape(status_word), s)
    if not operative or any(v in item for item in operative for v in ['可能', '如获', '拟申请']):
        raise ValueError('No unconditional issuer implementation at the dated resumption')
    return dict(effective_date=effective, is_st=1, source_rule_clause=clause,
                source_rule_edition=rule['edition_heading'], source_rule_excerpt=passage,
                explicit_issuer_one_day_halt_verified=True,
                explicit_issuer_resumption_and_implementation_verified=True,
                historical_rule_period_and_category_verified=True,
                annual_report_transition_used=bool(transition),
                native_flag_used_to_choose_official_date=False)
