"""Extract an archived announcement's text without scripts, styles or quote data."""
from html import unescape
from html.parser import HTMLParser
from datetime import date
import re
import unicodedata


def remove_page_footer_inside_date(text):
    """Remove a footer only when it interrupts a valid literal calendar date.

    Both the isolated page-number line and a real form feed are required.
    Dates printed as an invalid month remain invalid; ordinary footer lines
    and monetary expressions are untouched.
    """
    pattern=r'[ \t]*\n[ \t]*\d{1,3}[ \t]*\n\f[ \t\r\n]*'
    pieces=[];end=0
    for m in re.finditer(pattern,text):
        left=re.sub(r'\s+','',text[max(0,m.start()-70):m.start()])
        right=re.sub(r'\s+','',text[m.end():m.end()+70])
        joined=left+right;valid=False
        for token in re.finditer(r'(20\d{2})年(\d{1,2})月(\d{1,2})日',joined):
            if not token.start()<len(left)<token.end():continue
            try:date(*map(int,token.groups()))
            except ValueError:continue
            valid=True;break
        pieces.append(text[end:m.start()]);pieces.append('' if valid else m[0]);end=m.end()
    pieces.append(text[end:]);return ''.join(pieces)


def notice_lifecycle(title):
    title=unicodedata.normalize('NFKC',title).strip()
    if re.search(r'\((?:已取消|已撤回|已作废)\)\s*$',title):return 'CANCELLED'
    if re.search(r'\((?:更新后|修订后|更正后)\)\s*$',title):return 'UPDATED'
    return 'UNMARKED'


def status_notice_exclusion(title):
    """Separate stock-status originals from third-party and governance reports."""
    title=unicodedata.normalize('NFKC',title)
    if ('债券' in title and '股票' not in title) or any(v in title for v in ['评级','中诚信','联合信用','受托管理事务报告']):
        return 'bond_or_third_party_report_not_stock_status_original'
    if ('章程' in title or '公司部分制度' in title) and not any(v in title for v in ['风险警示','特别处理']):
        return 'governance_document_not_stock_status_original'
    return None


class AnnouncementHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.excluded=0;self.parts=[]
    def handle_starttag(self,tag,attrs):
        if tag in {'script','style'}:self.excluded+=1
        if not self.excluded and tag in {'p','br','div','tr','h1','h2'}:self.parts.append('\n')
    def handle_endtag(self,tag):
        if tag in {'script','style'}:self.excluded=max(0,self.excluded-1)
    def handle_data(self,data):
        if not self.excluded:self.parts.append(data)


def announcement_html_text(body):
    for encoding in ['utf-8-sig','gb18030']:
        try:text=body.decode(encoding);break
        except UnicodeDecodeError:continue
    else:raise ValueError('Unsupported announcement HTML encoding')
    parser=AnnouncementHTML();parser.feed(text)
    return unescape(''.join(parser.parts))
