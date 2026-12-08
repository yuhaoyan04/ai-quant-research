"""Read explicit risk-warning effective dates, including partial withdrawal."""

import re
import unicodedata
from datetime import date


DATE=r'(20\d{2})年(\d{1,2})月(\d{1,2})(?:日|(?=起|开市))'
PARTIAL_DATE=r'(?<![\d年])(\d{1,2})月(\d{1,2})日'


def retained_warning(text):
    return bool(re.search(r'(?:继续|仍需|仍将|同时|暨|并|及|和)(?:被)?(?:实施|实行)(?:财务类)?(?:其他|退市)?(?:风险警示|特别处理)|仍被予以其他特别处理',text))


def latest_contemporaneous_states(events,effective_date):
    eligible=[e for e in events if e['notice_date']<=effective_date]
    if not eligible:return set(),None
    latest=max(e['notice_date'] for e in eligible)
    return {int(e['is_st']) for e in eligible if e['notice_date']==latest},latest


def continuing_status_observation(text,title,publication_date):
    """Observe an existing ST state; do not invent a new transition date.

    Both an unambiguous continuation statement and the original first-page ST
    security name are required. A pending implementation alone is insufficient.
    """
    title=unicodedata.normalize('NFKC',title)
    continuation=r'(?:继续|仍将|叠加)(?:被)?(?:实施|实行)(?:财务类)?(?:其他|退市)?(?:风险(?:风险)?警示|特别处理)|实施(?:其他|退市)?风险警示叠加'
    explicit=bool(re.search(continuation,title)) or bool(re.search(r'不能撤销股票交易其他风险警示',title))
    first=re.sub(r'\s+','',unicodedata.normalize('NFKC',text.split('\f',1)[0]))
    name=re.search(r'(?:证券|股票)(?:简称|名称)[:：](G?(?:S)?[\*★☆]?ST[\u4e00-\u9fffA-Z0-9]{1,12})',first)
    body=re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
    # An additional warning leaves an existing ST name unchanged even when
    # the announcement header copied the old normal name. Require all three
    # facts from the issuer: an added warning, unchanged ST name, and no halt.
    unchanged=re.search(r'(?:公司)?股票简称仍为[“\"](G?(?:S)?[\*★☆]?ST[^”\"]+)[”\"]',body)
    if name is None:
        if not (unchanged and '叠加' in title and '股票不停牌' in body):return None
        name=unchanged
    if re.search(r'公司股票(?:交易)?(?:目前)?已被(?:实施|实行)(?:退市|其他)?风险警示',body):explicit=True
    if not explicit:
        clauses=re.split('[。；]',body)
        explicit=any(re.search(continuation,c) and '股票' in c and not any(v in c for v in ['若','如果','可能','申请']) for c in clauses)
    if not explicit:return None
    return dict(observation_date=publication_date,is_st=1,basis='explicit_continuation_statement_and_current_first_page_ST_name',
        new_effective_event_inferred=False,source_security_name=name[1])


def non_effective_status_notice(title,text):
    """Classify forecasts or unapproved requests; assert no risk-status value."""
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
    # These categories describe this document only. They neither cancel an
    # existing warning nor establish its effective date.
    has_effective=bool(risk_status_events(text))
    if not has_effective:
        if '影响消除' in title and re.search(r'公司股票不会因[^。]{0,120}被实施退市风险警示',s):
            return 'EXPLICIT_NO_NEW_WARNING_IMPLEMENTATION'
        if '监管工作函' in title and re.search(r'做好公司股票实施退市风险警示有关工作',s):
            return 'REGULATORY_WORK_REQUEST_WITHOUT_EFFECTIVE_DATE'
        if '补充' in title and re.search(r'预计公司[^。]{0,100}年度财务报表披露后将触及',s):
            return 'FORECAST_PENDING_ANNUAL_DISCLOSURE_WITHOUT_EFFECTIVE_TRANSITION'
        if '更正' in title:
            changed=re.findall(r'(?:现更正为|更正后内容)[:：](.*?)(?=\d+[.、]原公告披露|特此公告|除上述更正内容|$)',s)
            if changed and not any(re.search(DATE+'|'+PARTIAL_DATE,c) for c in changed):
                return 'DISCLOSURE_CORRECTION_WITHOUT_NEW_EFFECTIVE_DATE'
    if any(k in title for k in ['业绩预亏','业绩预告','业绩快报']):
        # An actual dated implementation takes precedence over a forecast title.
        has_dated_action=bool(re.search(r'(?:起始日|实施日)[:：]?'+DATE,s) or
            re.search(r'股票(?:交易)?(?:将)?(?:于|自)'+DATE+r'(?:起)?(?:被)?(?:实施|实行)',s))
        if not has_dated_action and any(k in s for k in ['可能被','将被','将面临','存在被','存在可能']):return 'FORECAST_WITHOUT_EFFECTIVE_TRANSITION'
    if re.search(r'(?:此|本次)申请尚需获得(?:深圳证券交易所|上海证券交易所|证券交易所|深交所|上交所)的?核准',s):
        return 'REQUEST_PENDING_EXCHANGE_APPROVAL_NOT_EFFECTIVE'
    if any(k in title for k in ['不用被实行','免于被实施']):return 'EXPLICIT_NO_NEW_WARNING_IMPLEMENTATION'
    if re.search(r'待(?:本公司|公司)?股票(?:恢复上市|复牌)(?:首日|之日)',s):
        return 'IMPLEMENTATION_CONDITIONAL_ON_FUTURE_RESUMPTION_DATE_NOT_DECLARED'
    if any(k in title for k in ['补充','更正']) and any(k in s for k in ['其他内容不变','其它内容不变']):
        tail=re.split(r'补充公告如下[:：]|更正如下[:：]|现更正为[:：]',s,maxsplit=1)
        if len(tail)==2:
            changed=tail[1].split('特此公告',1)[0]
            if not re.search(DATE+'|'+PARTIAL_DATE,changed) and not any(k in changed for k in ['撤销','撤消','不予实施','不再实施','恢复正常']):
                return 'DISCLOSURE_SUPPLEMENT_WITHOUT_NEW_EFFECTIVE_DATE'
    return None


def risk_status_events(text,publication_date=None):
    # pdftotext can insert a page-number footer into a date split across pages:
    # "2008年5\n  1\n\f月9日" must remain May, not become month 51.
    # Only strip the isolated footer at an actual form-feed/date-unit boundary;
    # a literal invalid month in the source is never repaired by guesswork.
    text=re.sub(r'(\d)[ \t]*\n[ \t]*\d{1,3}[ \t]*\n\f\s*(?=[年月日])',r'\1',text)
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text));out=[]
    boundaries=[i for marker in ['本公司','公司及董事会','重要提示'] if 0<(i:=s.find(marker))<1000]
    heading=s[:min(boundaries)] if boundaries else s[:250]
    heading_retains=retained_warning(heading) or bool(re.search(r'撤[销消][^。]{0,45}退市风险警示[,，](?:实行|实施)其他特别处理',heading))
    full_withdrawal_heading=bool(re.search(r'撤销退市风险警示(?:及|和)其他风险警示',heading))
    if '撤销' in heading and not full_withdrawal_heading:
        explicit_current_retention=(bool(re.search(r'公司股票交易仍被予以其他特别处理',s)) or
            bool(re.search(r'本次股票交易撤销其他风险警示后[,，]公司股票简称仍为[“"\'](?:S)?\*?ST',s)))
        if explicit_current_retention:heading_retains=True
    if ('撤销' in heading and '退市' in heading and not re.search(r'撤销退市风险警示(?:及|和)其他风险警示',heading)
        and re.search(r'撤[销消][^。]{0,40}退市风险警示[^。]{0,20}(?:仍需实施|仍被予以|仍将实行)其他特别处理',s)):
        heading_retains=True
    heading_action=None
    if heading_retains:heading_action=1
    elif re.search(r'(?:关于)?[^。]{0,65}继续(?:被)?实施(?:其他|退市)?风险警示',heading):heading_action=1
    elif re.search(r'(?:关于)?[^。]{0,65}撤[销消][^。]{0,25}(?:风险警示|特别处理)',heading):heading_action=0
    elif re.search(r'(?:关于)?[^。]{0,65}(?:实施|实行)[^。]{0,15}(?:风险警示|特别处理)',heading):heading_action=1
    if any(v in heading for v in ['申请','可能','拟被','可能被']):heading_action=None
    # Inherit a year only from the nearest preceding full date in the same
    # dated narrative. Keep original offsets and never infer it from native flags.
    expanded=[];end=0;year=None;inferred_offsets=set();length=0
    for match in re.finditer(DATE+'|'+PARTIAL_DATE,s):
        between=s[end:match.start()];expanded.append(between);length+=len(between)
        if match[0][:4].isdigit() and '年' in match[0]:
            year=match[0][:4];expanded.append(match[0]);length+=len(match[0])
        else:
            inferred_year=year
            if publication_date:
                published=date.fromisoformat(publication_date);month,day=map(int,match.groups()[-2:]);candidates=[]
                for candidate_year in [published.year-1,published.year,published.year+1]:
                    try:candidate=date(candidate_year,month,day)
                    except ValueError:continue
                    candidates.append((abs((candidate-published).days),candidate_year))
                if candidates:
                    distance,nearest=min(candidates)
                    if distance<=90:inferred_year=str(nearest)
            value=(inferred_year+'年' if inferred_year else '')+match[0]
            if inferred_year:inferred_offsets.add(length)
            expanded.append(value);length+=len(value)
        end=match.end()
    expanded.append(s[end:]);s=''.join(expanded)
    for m in re.finditer(DATE,s):
        after=s[m.end():m.end()+180].lstrip(',，')
        # Do not attach a later date's action to an earlier suspension date.
        next_date=re.search(DATE,after)
        if next_date:after=after[:next_date.start()]
        prefix=s[max(0,m.start()-40):m.start()]
        subject_clause=re.split(r'[。；]',s[max(0,m.start()-260):m.start()])[-1]
        # A condition placed before the date is still a condition. Restrict to
        # this sentence so an earlier rejected plan does not suppress a later
        # exchange decision in the same bulletin.
        clause=re.split(r'[。；！？]',s[:m.start()])[-1]
        if re.search(r'(?:如果|假如|倘若|若|如)(?=公司|本公司|其|在|截至|届时|未|仍|不能|无法|继续)[^。；]{0,90}(?:未|不能|无法|仍|继续)[^。；]{0,90}$',clause):
            continue
        if not any(k in prefix for k in ['公司','股票','证券','摘牌','终止上市','起始日','实施日','复牌日','复牌时间','撤销日','生效日','开始日']) and not (heading_action is not None and '公司' in prefix) and not re.search(r'(?:公司|本公司)股票',subject_clause) and not re.match(r'(?:公司|本公司)股票',after):continue
        immediate=after[:35]
        date_label=bool(re.search(r'(?:风险警示|特别处理)[^。；]{0,12}(?:起始日|实施日|撤销日|生效日|日期|开始日)(?:为|是)?[:：]?$',prefix))
        delisting_label=bool(re.search(r'退市整理期[^。；]{0,16}(?:起始日|开始交易日)(?:为|是)?[:：]?$',prefix))
        terminal_label=bool(re.search(r'(?:摘牌|终止上市)(?:日期|时间|日)?(?:为|是)?[:：]?$',prefix))
        if not date_label and not delisting_label and not terminal_label and re.match(r'(?:\([^)]*\))?(?:起|开始|进入|实行|恢复|公司股票|简称|撤除|取消|摘牌|终止|开市起|开市时起|开市|开盘起|开盘|被|将|由|在|复牌|撤销|撤消|实施|继续|退市)',after) is None:continue
        suspension_first=re.match(r'(?:\([^)]*\))?(?:开市时?|开盘)?(?:起|开始){0,2}[,，]?(?:公司股票)?(?:将|继续)?(?:停牌|暂停交易|暂停上市)',after)
        # Even a table cell headed "实施起始日" can describe the halt first:
        # "5月2日停牌一天，自5月3日起实施". The literal action takes priority
        # over its broad table heading; no native status is consulted.
        if not delisting_label and not terminal_label and suspension_first:continue
        action=re.split(r'[。；]|[一二三四五六七八九十]、',after,maxsplit=1)[0]
        plain=re.sub('[“”"\'‘’]','',action)
        # A reporting date or publication of a possible-warning notice is not
        # an effective risk-status date. Require an actual, nonconditional action.
        first_action=re.search(r'实施|实行|撤[销消]|恢复|终止|摘牌|变更为|改为|进入退市',plain)
        conditional_scope=plain[:first_action.start()] if first_action else plain[:80]
        if not date_label and not delisting_label and not terminal_label and any(v in conditional_scope for v in ['可能','预计','假如','如果']):continue
        if re.match(r'(?:在|于)[^。；]{0,80}(?:披露|刊登|发布)',plain):continue
        is_st=None;basis=None;listing_state=None
        if terminal_label or (re.search(r'(?:摘牌|终止上市)(?!风险)',plain[:50]) and not any(v in plain[:50] for v in ['可能','预计','若','如'])):
            is_st=0;basis='explicit_exchange_delisting_date';listing_state='DELISTED'
        elif delisting_label:
            is_st=0;basis='explicit_delisting_period_start_label';listing_state='DELISTING_PERIOD'
        elif date_label:
            # The text after a date-only table cell can be the next section's
            # historical narrative. Its action cannot override this cell's label.
            retained=retained_warning(prefix)
            is_st=1 if retained else 0 if ('撤销' in prefix or '撤消' in prefix) else 1
            basis='continued_warning_in_effective_date_label' if retained else 'explicit_warning_start_date_label'
        elif re.search(r'(?:进入|起进入)[^。；]{0,12}退市整理期|(?:起|开始)[^。；]{0,12}退市整理期交易',plain):
            is_st=0;basis='explicit_delisting_period_start';listing_state='DELISTING_PERIOD'
        elif retained_warning(plain):
            is_st=1;basis='continued_risk_warning_after_partial_withdrawal'
        elif re.search(r'(?:被实施|实施|叠加实施|被实行|实行)(?:退市|其他)?风险警示|(?:实施|实行)(?:其他)?特别处理',plain):
            is_st=1;basis='explicit_warning_implementation'
        elif re.search(r'(?:实行|实施)(?:退市风险的特别处理|警示存在终止上市风险的特别处理)',plain):
            is_st=1;basis='explicit_legacy_warning_implementation'
        elif re.search(r'撤[销消][^。；]{0,35}(?:退市风险警示|其他风险警示|其他特别处理|特别处理)',plain):
            is_st=0;basis='explicit_warning_withdrawal'
        if is_st is None and date_label:
            is_st=0 if '撤销' in prefix else 1;basis='explicit_warning_start_date_label'
        if is_st is None and heading_action is not None and ('复牌' in action or '恢复交易' in action or '恢复正常交易' in action):
            is_st=heading_action;basis='issuer_retained_warning_heading_and_resumption_date' if heading_retains else 'issuer_notice_heading_and_explicit_resumption_date'
        # A full stop often separates the effective action and its new stock
        # name. Stay inside this dated section and stop before another date.
        name_tail=re.split(r'[一二三四五六七八九十]、|第[一二三四五六七八九十]+节',after,maxsplit=1)[0]
        names=list(re.finditer(r'(?<!债券)(?:股票|证券)?简称(?:(?!代码|[。；]).){0,70}?(?:变更为|变为|改为|仍为)[“”"\'‘’]([^”"\'‘’]+)[”"\'‘’]',prefix+m[0]+name_tail))
        if names:
            name=names[-1][1].upper().removeprefix('G')
            is_st=int(bool(re.match(r'^(?:S)?[\*★☆]?ST',name)))
            basis='effective_new_name_in_original_issuer_notice'
            if is_st:listing_state=None
        else:
            unquoted=list(re.finditer(r'(?:股票|证券)简称[^。；]{0,55}?(?:变更为|变为|改为)(G?(?:S)?[\*★☆]?ST[\u4e00-\u9fffA-Z0-9]{1,14})(?=[;；,，。])',prefix+m[0]+name_tail))
            if unquoted:is_st=1;basis='effective_unquoted_ST_name_in_original';listing_state=None
            elif retained_warning(name_tail):is_st=1;basis='explicit_retained_warning_in_dated_section';listing_state=None
        if is_st is None and ('恢复上市' in action or '恢复交易' in action) and re.search(r'公司股票将撤销(?:其他特别处理|其他风险警示)',s[:1800]):
            is_st=0;basis='explicit_resumption_and_full_withdrawal_in_same_issuer_notice'
        if is_st is None:continue
        try:day=date(int(m[1]),int(m[2]),int(m[3])).isoformat()
        except ValueError:continue
        withdrawal_text=re.sub('[“”"\'‘’]','',prefix+m[0]+action)
        partial_withdrawal=(is_st==0 and basis in {'explicit_warning_withdrawal','explicit_warning_start_date_label'}
            and bool(re.search(r'撤[销消][^。；]{0,35}(?:退市风险警示|其他风险警示)',withdrawal_text)) and not any(v in withdrawal_text for v in ['及其他风险警示','和其他风险警示','及其他特别处理']))
        if partial_withdrawal and heading_retains:
            is_st=1;basis='partial_withdrawal_and_explicit_current_retention';partial_withdrawal=False
        out.append(dict(effective_date=day,is_st=is_st,basis=basis,listing_state=listing_state,date_year_basis='publication_or_context_year' if m.start() in inferred_offsets else 'explicit_full_date',snippet=prefix+m[0]+after,
            partial_withdrawal_only=partial_withdrawal))
    # A generic heading applied to a resumption clause is weaker than an
    # explicit same-document statement of the effective name or retained ST.
    # Preserve the inference as superseded instead of suppressing real conflicts.
    for event in out:
        weak=event['basis']=='issuer_notice_heading_and_explicit_resumption_date' or event['partial_withdrawal_only']
        strong=[r for r in out if r['effective_date']==event['effective_date'] and r['basis']!='issuer_notice_heading_and_explicit_resumption_date' and not r['partial_withdrawal_only']]
        event['controlling_for_document_day']=not (weak and len({r['is_st'] for r in strong})==1)
        # A broad table label can contain a copied "及实施其他" while the
        # same document's operative dated clause withdraws both warnings.
        # Only that specific ambiguity can be resolved by the full-withdrawal
        # heading AND an explicit new normal name AND the dated operative
        # withdrawal. Two conflicting operative clauses remain unresolved.
        same_day=[r for r in out if r['effective_date']==event['effective_date']]
        normal_name=any(r['is_st']==0 and r['basis']=='effective_new_name_in_original_issuer_notice' for r in same_day)
        full_withdrawal=any(r['is_st']==0 and r['basis']=='explicit_warning_withdrawal' and
            re.search(r'开市起撤销退市风险警示(?:及|和)其他风险警示',r['snippet']) for r in same_day)
        if (full_withdrawal_heading and normal_name and full_withdrawal and event['is_st']==1 and
            event['basis']=='continued_warning_in_effective_date_label'):
            event['controlling_for_document_day']=False
            event['source_internal_table_label_superseded']=True
    return out
