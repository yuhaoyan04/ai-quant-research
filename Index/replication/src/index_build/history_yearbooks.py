"""Typed fields in official historical tables; blanks never become zero."""
from datetime import date
from decimal import Decimal
import re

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
