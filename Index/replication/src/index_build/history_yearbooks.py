"""Typed fields in official historical tables; blanks never become zero."""
from datetime import date
from decimal import Decimal
import re
import unicodedata

DAY=r'20\d{2}-\d{1,2}-\d{1,2}'
BONUS=re.compile(r'^(\d{6})\s+(.+?)\s+(\d+(?:\.\d+)?)\s+('+DAY+r')\s+(-|'+DAY+r')\s+(-|'+DAY+r')\s+([\d,]+(?:\.\d+)?)\s*$')


def parse_csdc_bonus_table(text):
    out=[];section=None
    for page_number,page in enumerate(text.split('\f'),1):
        # Section selection precedes numerical parsing; a similarly shaped
        # cash-dividend, bond or aggregate table cannot supply stock ratios.
        for line in page.splitlines():
            heading=re.search(r'4\.(\d+)([ab])\s+2006\s*年',line)
            if heading:section=(int(heading[1]),heading[2])
            if section is None or section[0]!=11:continue
            m=BONUS.match(line.strip())
            if m is None:continue
            code,name,bonus,reg,ex,listing,total=m.groups()
            if not code.startswith(('0','3','6')):continue
            def iso(s):return date(*map(int,s.split('-'))).isoformat() if s!='-' else None
            out.append(dict(instrument_id=('sh.' if section[1]=='a' else 'sz.')+code,
                source_security_name=name.strip(),bonus_per_ten=str(Decimal(bonus)),
                bonus_per_share=str(Decimal(bonus)/10),registration_date=iso(reg),
                ex_date=iso(ex),share_listing_date=iso(listing),total_shares_in_ten_thousands=str(Decimal(total.replace(',',''))),
                pdf_page=page_number,source_table='4.11'+section[1],source_line=line.strip(),
                missing_dates_not_inferred=True,actual_cash_not_inferred=True,full_physical_account_admission=False))
    return out


def parse_sse_bonus_reference_table(text,statistical_year=2006):
    """Read explicit ex-prices, keeping the table's share ratio uninterpreted.

    This retrospective quotation table is not a public holder's entitlement
    schedule. Its printed bonus ratio must never become owned shares.
    """
    day=r'20\d{2}\.\d{2}\.\d{2}'
    number=r'\d+(?:\.\d+)?'
    if statistical_year not in [2006,2007,2008]:raise ValueError('Unsupported audited SSE yearbook layout')
    row=re.compile(r'^(60\d{4})\s+(.+?)\s+('+day+r')\s+('+day+r')\s+('+day+r')\s+('+number+r')\s+('+number+r')\s+('+number+r')\s*$')
    records=[]
    for page_number,page in enumerate(text.split('\f'),1):
        heading=re.sub(r'\s+','',unicodedata.normalize('NFKC',page[:900]))
        typed_heading=(f'{statistical_year}年度上市公司送股' in heading) if statistical_year==2006 else (
            f'上海证券交易所统计年鉴{statistical_year+1}卷' in heading and
            re.search(r'^\s*上市公司送股\s*$',page[:1000],re.M) is not None)
        if not typed_heading or 'Ex-Price' not in page[:1300]:continue
        for line in page.splitlines():
            m=row.fullmatch(line.strip())
            if not m:continue
            code,name,registration,ex,listing,close,reference,ratio=m.groups()
            dates=[]
            for value in [registration,ex,listing]:
                try:dates.append(date(*map(int,value.split('.'))).isoformat())
                except ValueError:dates.append(None)
            records.append(dict(instrument_id='sh.'+code,source_security_name=name.strip(),registration_date=dates[0],
                ex_date=dates[1],share_listing_date=dates[2],printed_close_price=close,printed_ex_price=reference,
                printed_bonus_ratio_not_holder_entitlement=ratio,source_dates_valid=None not in dates,
                pdf_page=page_number,source_line=line.strip(),source_table=f'SSE_{statistical_year}_Bonus_Shares_Ex_Price',
                original_historical_availability_proved=False,actual_holder_shares_inferred=False,full_physical_account_admission=False))
    return records


def parse_sse_status_factbook(text,statistical_year):
    """Read only explicit implementation tables, not general name changes.

    A second date in a withdrawal row is the announcement date. Neither that
    date nor a general name-change table can replace the implementation column.
    """
    records=[]
    day=re.compile(r'(?<!\d)(20\d{2})(?:[-/.](\d{1,2})[-/.](\d{1,2})|(\d{2})(\d{2}))(?!\d)')
    for page_number,page in enumerate(text.split('\f'),1):
        s=unicodedata.normalize('NFKC',page);flat=re.sub(r'\s+','',s)
        addition=bool(re.search(str(statistical_year)+r'年(?:实施)?退市风险警示(?:的)?公司',flat[:450]))
        withdrawal=(str(statistical_year)+'年取消特别处理的公司' in flat[:450] and '(一)取消特别处理' in flat[:550])
        if not ((addition or withdrawal) and '实施' in flat[:650] and '起始日' in flat[:650]):continue
        if withdrawal:s=re.split(r'\(二\)',s,maxsplit=1)[0]
        for line in s.splitlines():
            m=re.match(r'^\s*\d+\s+(60\d{4})\s+(.+)$',line)
            if not m:continue
            dates=list(day.finditer(m[2]))
            if not dates:continue
            values=[]
            for d in dates:
                year,month,dom,m2,d2=d.groups()
                try:values.append(date(int(year),int(month or m2),int(dom or d2)).isoformat())
                except ValueError:values.append(None)
            if values[0] is None:continue
            # A row with another implementation year belongs to an ongoing
            # roster, not necessarily to this year's new events. Keep its date.
            records.append(dict(instrument_id='sh.'+m[1],effective_date=values[0],is_st=0 if withdrawal else 1,
                source_announcement_date=values[1] if withdrawal and len(values)==2 else None,
                source_table='full_warning_withdrawal' if withdrawal else 'delisting_risk_warning_implementation',
                statistical_year=statistical_year,pdf_page=page_number,source_line=line.strip(),
                effective_date_from_explicit_implementation_column=True,
                source_is_retrospective_not_contemporaneous_receipt=True))
    return records
