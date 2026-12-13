from pathlib import Path
from html.parser import HTMLParser
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;INDEX=HERE.parents[2]
sys.path.insert(0,str(INDEX/'enhancement/scripts'))
from check_reader_math import extract_formulas
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Math(HTMLParser):
 def __init__(self):super().__init__();self.rows=[];self.active=None;self.images=[]
 def handle_starttag(self,tag,attrs):
  if tag=='math-renderer':self.active=[];self.rows.append(self.active)
  if tag=='img':self.images.append(dict(attrs))
 def handle_data(self,data):
  if self.active is not None:self.active.append(data)
 def handle_endtag(self,tag):
  if tag=='math-renderer':self.active=None
mf=json.loads((HERE/'manifest.json').read_text())
for name,pin in mf['files_sha256'].items():assert sha(HERE/name)==pin,name
receipt=json.loads((HERE/'receipt.json').read_text());assert sha(INDEX/'PROJECT.md')==receipt['report_sha256']
parser=Math();parser.feed((HERE/'github-rendered.html').read_text())
actual=[f for row in parser.rows for f in extract_formulas(''.join(row))]
expected=extract_formulas((INDEX/'PROJECT.md').read_text())
assert [(f.display,f.latex) for f in actual]==[(f.display,f.latex) for f in expected]
results=json.loads((HERE/'mathjax-results.json').read_text())
assert len(results)==len(actual)==receipt['expected_formulas']
for f,r in zip(actual,results):
 assert f.latex==r['latex'] and f.display==r['display'] and r['passed']
 assert 'data-mjx-error' not in r['svg'] and 'data-mml-node="merror"' not in r['svg']
print(json.dumps(dict(passed=True,github_math_nodes=len(actual),mathjax_formulas=len(results),changed_formula_tokens=0)))

preview='diagrams/research-workflow-20261213/overview.drawio.svg'
assert any(i.get('src')==preview and i.get('alt','').startswith('流程图A') for i in parser.images)
image=json.loads((HERE/'image-response.json').read_text())
assert image['passed'] and image['status']==200 and image['content_type'].startswith('image/svg+xml')
assert sha(INDEX/preview)==image['sha256']
browser=json.loads((HERE/'preview-browser.json').read_text())
assert browser['passed'] and browser['natural_width']==1320 and browser['natural_height']==1120
print('PASS GitHub inline SVG, live image delivery and browser preview')
