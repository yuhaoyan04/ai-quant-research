"""Extract an archived announcement's text without scripts, styles or quote data."""
from html import unescape
from html.parser import HTMLParser
import re
import unicodedata


def notice_lifecycle(title):
    title=unicodedata.normalize('NFKC',title).strip()
    if re.search(r'\((?:已取消|已撤回|已作废)\)\s*$',title):return 'CANCELLED'
    if re.search(r'\((?:更新后|修订后|更正后)\)\s*$',title):return 'UPDATED'
    return 'UNMARKED'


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
