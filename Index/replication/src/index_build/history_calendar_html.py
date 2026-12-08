"""Project only the explicitly headed dividend table from a company page."""
from datetime import date
from html.parser import HTMLParser
import re
import unicodedata


class DividendTable(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth=0;self.table_count=0;self.in_title=False;self.title='';self.text=[];self.rows=[];self.row=[];self.cell=None

    def handle_starttag(self,tag,attrs):
        if tag=='title':self.in_title=True
        if tag=='table':
            if self.depth:self.depth+=1
            elif dict(attrs).get('id')=='sharebonus_1':self.depth=1;self.table_count+=1
        if self.depth:
            if tag=='tr':self.row=[]
            if tag in ['td','th']:self.cell=[]

    def handle_data(self,data):
        if self.in_title:self.title+=data
        if self.depth:
            self.text.append(data)
            if self.cell is not None:self.cell.append(data)

    def handle_endtag(self,tag):
        if tag=='title':self.in_title=False
        if self.depth:
            if tag in ['td','th'] and self.cell is not None:
                self.row.append(re.sub(r'\s+','',''.join(self.cell)));self.cell=None
            if tag=='tr':self.rows.append(self.row);self.row=[]
            if tag=='table':self.depth-=1


def sina_dividend_calendar(text,code):
    parser=DividendTable();parser.feed(text);parser.close()
    if parser.table_count!=1:raise ValueError('Missing or duplicate named dividend table')
    if not re.search(r'(?<!\d)'+re.escape(code)+r'(?!\d)',parser.title):raise ValueError('Unverified company identity in source title')
    heading=re.sub(r'\s+','',unicodedata.normalize('NFKC',''.join(parser.text)))
    if not all(v in heading for v in ['公告日期','每10股','送股','转增','派息(税前)','红股上市日']):raise ValueError('Unknown dividend header, tax basis or units')
    records=[];excluded=0
    def day(value):
        if value in ['', '--','-','暂无']:return None
        return date.fromisoformat(value).isoformat()
    for row in parser.rows:
        if not row or not re.fullmatch(r'20\d{2}-\d{2}-\d{2}|19\d{2}-\d{2}-\d{2}',row[0]):continue
        if len(row)!=9:raise ValueError('Changed dividend column layout')
        if row[4]!='实施':excluded+=1;continue
        numbers=[]
        for value in row[1:4]:
            if value in ['', '--','-']:numbers.append(None)
            elif re.fullmatch(r'\d+(?:\.\d+)?',value):numbers.append(value)
            else:raise ValueError('Unrecognized distribution number; never substitute zero')
        records.append(dict(notice_date=day(row[0]),bonus_per_ten=numbers[0],reserve_per_ten=numbers[1],cash_per_ten=numbers[2],
            ex_date=day(row[5]),record_date=day(row[6]),stock_listing_date=day(row[7]),implementation_status=row[4]))
    if not records and not excluded and '暂时没有数据' not in heading:raise ValueError('No recognized rows and no explicit empty-table marker')
    return dict(records=records,nonimplemented_rows_excluded=excluded,issuer_title_code_verified=True,
        actual_cash_payment_date_not_inferred_from_listing=True,empty_table_not_zero_distribution_proof=True)
