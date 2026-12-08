"""Read an explicitly labelled security-code word from first-page PDF geometry."""
import re
from xml.etree import ElementTree


def labelled_security_code(bbox_html):
    tree=ElementTree.fromstring(bbox_html)
    words=tree.findall('.//{http://www.w3.org/1999/xhtml}word')
    labels=[w for w in words if re.fullmatch(r'(?:证券|股票)代码[:：]?',w.text or '')]
    codes=set()
    for word in words:
        if not re.fullmatch(r'\d{6}',word.text or ''):continue
        for label in labels:
            if (abs(float(word.attrib['yMin'])-float(label.attrib['yMin']))<=1 and
                0<=float(word.attrib['xMin'])-float(label.attrib['xMax'])<=35):
                codes.add(word.text)
    if len(codes)!=1:raise ValueError('No unique explicitly labelled first-page security-code word')
    return next(iter(codes))
