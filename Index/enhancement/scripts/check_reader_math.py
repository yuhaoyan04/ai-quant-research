"""Restricted LaTeX lint and fully offline KaTeX/Chromium report validation."""
import argparse
from dataclasses import asdict,dataclass
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENT=ROOT.parent/'PROJECT.md'
DEFAULT_OUTPUT=ROOT/'analysis/csi1000-reader-math-validation-20261212-v1'
ALLOWED=set('Delta Sigma alpha approx bar begin cdot cdots end epsilon eta exp frac ge geq in kappa le left leq log mathcal mathrm max min omega overline propto qquad quad rho right sigma sqrt sum text tfrac times top widehat widetilde'.split())
FORBIDDEN=set('operatorname def gdef edef xdef let futurelet newcommand renewcommand providecommand DeclareMathOperator newenvironment renewenvironment csname endcsname input include require autoload href url htmlClass htmlId htmlStyle htmlData includegraphics style class cssId textcolor color unicode verb catcode'.split())
CONTROL_SYMBOLS=set('\\,;:! %_{}|$#&')


@dataclass(frozen=True)
class Formula:
    ordinal:int
    start:int
    end:int
    line:int
    display:bool
    latex:str


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def escaped(text,index):
    count=0;index-=1
    while index>=0 and text[index]=='\\':count+=1;index-=1
    return bool(count%2)


def math_visible_source(text):
    """Mask fenced and inline code, preserving every character offset/newline."""
    data=list(text);offset=0;fence=None
    for line in text.splitlines(keepends=True):
        opening=re.match(r'^\s{0,3}(`{3,}|~{3,})',line)
        if fence is not None or opening:
            for j,c in enumerate(line):
                if c!='\n':data[offset+j]=' '
            if fence is None:fence=(opening.group(1)[0],len(opening.group(1)))
            elif re.match(r'^\s{0,3}'+re.escape(fence[0])+'{'+str(fence[1])+r',}\s*$',line):fence=None
        offset+=len(line)
    masked=''.join(data);i=0
    while i<len(masked):
        if masked[i]!='`':i+=1;continue
        end=i+1
        while end<len(masked) and masked[end]=='`':end+=1
        token=masked[i:end];close=masked.find(token,end)
        if close<0:i=end;continue
        for j in range(i,close+len(token)):
            if data[j]!='\n':data[j]=' '
        i=close+len(token)
    return ''.join(data)


def extract_formulas(text):
    source=math_visible_source(text);result=[];i=0
    while i<len(source):
        if source[i]!='$' or escaped(source,i):i+=1;continue
        display=source.startswith('$$',i);width=2 if display else 1;j=i+width
        while j<len(source):
            if source[j]=='$' and not escaped(source,j) and (not display or source.startswith('$$',j)):break
            j+=1
        if j>=len(source):raise ValueError(f'Unclosed math delimiter at line {source.count(chr(10),0,i)+1}')
        body=text[i+width:j]
        if not body.strip():raise ValueError('Empty math formula')
        if not display and '\n' in body:raise ValueError('Inline math must stay on one source line')
        result.append(Formula(len(result),i,j+width,text.count('\n',0,i)+1,display,body.strip()))
        i=j+width
    return result


def policy_errors(text,formulas):
    errors=[]
    for f in formulas:
        tag=f'line {f.line}, formula {f.ordinal}'
        if f.display:
            start_line=text.rfind('\n',0,f.start)+1;first_end=text.find('\n',f.start)
            closing=f.end-2;last_start=text.rfind('\n',0,closing)+1;last_end=text.find('\n',closing)
            if first_end<0:first_end=len(text)
            if last_end<0:last_end=len(text)
            if text[start_line:first_end].strip()!='$$' or text[last_start:last_end].strip()!='$$':errors.append(tag+': display delimiters must occupy separate lines')
        commands=re.findall(r'\\([A-Za-z]+|.)',f.latex)
        for command in commands:
            if command in FORBIDDEN:errors.append(tag+': forbidden macro \\'+command)
            elif command.isalpha() and command not in ALLOWED:errors.append(tag+': non-basic macro \\'+command)
            elif not command.isalpha() and command not in CONTROL_SYMBOLS:errors.append(tag+': unsupported control symbol '+repr(command))
        for environment in re.findall(r'\\(?:begin|end)\{([^}]+)\}',f.latex):
            if environment!='aligned':errors.append(tag+': only aligned environment is permitted')
        if re.search(r'[\u3400-\u9fff]',f.latex):errors.append(tag+': keep CJK prose outside math; use a basic roman variable and define it in prose')
        stack=[]
        for match in re.finditer(r'\\(?:begin|end)\{([^}]+)\}|(?<!\\)&|\\\\', f.latex):
            token=match.group(0)
            if token.startswith(r'\begin'):
                stack.append(match.group(1))
            elif token.startswith(r'\end'):
                name=match.group(1)
                if not stack or stack[-1]!=name:
                    errors.append(tag+': unmatched environment end '+name)
                else:
                    stack.pop()
            elif not stack:
                errors.append(tag+': alignment token outside an environment')
        if stack:
            errors.append(tag+': unclosed environment '+','.join(stack))
        level=0
        for i,c in enumerate(f.latex):
            if escaped(f.latex,i):continue
            if c=='{':level+=1
            if c=='}':level-=1
            if level<0:break
        if level!=0:errors.append(tag+': unbalanced unescaped braces')
    return sorted(set(errors))


def inspect_document(path):
    text=Path(path).read_text();formulas=extract_formulas(text);errors=policy_errors(text,formulas)
    return text,formulas,dict(document_sha256=digest(path),formulas=len(formulas),inline=sum(not f.display for f in formulas),
      display=sum(f.display for f in formulas),commands=sorted(set(re.findall(r'\\([A-Za-z]+)', '\n'.join(f.latex for f in formulas)))),policy_errors=errors)


def html_fixture(markdown,formulas):
    if 'READERMATHSLOT' in markdown:raise ValueError('Reserved fixture token occurs in source')
    for f in reversed(formulas):
        token=f'READERMATHSLOT{f.ordinal}END'
        markdown=markdown[:f.start]+(('\n\n'+token+'\n\n') if f.display else token)+markdown[f.end:]
    data=json.dumps(dict(markdown=markdown,formulas=[asdict(f) for f in formulas]),ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e')
    return '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Offline PROJECT math validation</title><link rel="stylesheet" href="vendor/katex.min.css">
<style>body{font-family:"Noto Sans CJK SC",sans-serif;margin:0;color:#172d39}main{max-width:1120px;padding:24px;margin:auto;line-height:1.85;overflow-wrap:anywhere}table{border-collapse:collapse;display:block;max-width:100%;overflow:auto}td,th{border:1px solid #d2dce1;padding:6px}pre{overflow:auto}.math-block{overflow-x:auto;overflow-y:hidden;max-width:100%;padding:8px 0}.math-inline{display:inline-block;max-width:100%;vertical-align:middle;overflow-x:auto;overflow-y:hidden}.figure-placeholder{display:block;border:1px dashed #ccd7dd;padding:10px;color:#617480}.math-error{color:#c00000}h1,h2,h3{line-height:1.4}footer{margin:24px}</style></head><body>
<main id="report"></main><footer>此离线页面验证原文全部公式及Markdown上下文；图像仅显示占位。它不代表所有宿主UI的排版完全相同。</footer>
<script src="vendor/markdown-it.min.js"></script><script src="vendor/katex.min.js"></script>
<script id="source" type="application/json">'''+data+'''</script><script>
const input=JSON.parse(document.getElementById('source').textContent),md=window.markdownit({html:false,linkify:false,typographer:false});
md.renderer.rules.image=(tokens,index)=>'<span class="figure-placeholder">原图占位：'+md.utils.escapeHtml(tokens[index].content)+'</span>';
let rendered=md.render(input.markdown);
for(const f of input.formulas){const token='READERMATHSLOT'+f.ordinal+'END';if(f.display)rendered=rendered.replace('<p>'+token+'</p>','<div class="math-block" id="formula-'+f.ordinal+'"></div>');else rendered=rendered.replace(token,'<span class="math-inline" id="formula-'+f.ordinal+'"></span>');}
document.getElementById('report').innerHTML=rendered;window.mathResults=[];
for(const f of input.formulas){const element=document.getElementById('formula-'+f.ordinal);try{if(!element)throw new Error('Missing fixture slot');katex.render(f.latex,element,{displayMode:f.display,throwOnError:true,strict:'error',trust:false,maxExpand:1000,maxSize:100,output:'htmlAndMathml'});window.mathResults.push({ordinal:f.ordinal,line:f.line,display:f.display,passed:true});}catch(error){if(element){element.classList.add('math-error');element.textContent=String(error);}window.mathResults.push({ordinal:f.ordinal,line:f.line,display:f.display,passed:false,error:String(error)});}}
window.mathFinished=true;</script></body></html>'''


def validate_markdown_roundtrip(formulas,visible_source):
    actual=extract_formulas(visible_source)
    expected=[(f.display,f.latex) for f in formulas]
    found=[(f.display,f.latex) for f in actual]
    if expected!=found:
        raise ValueError('Markdown changed math boundaries or LaTeX tokens')
    return dict(passed=True,formula_count=len(actual),changed_formulas=0)


def markdown_first_fixture(markdown,formulas):
    page=html_fixture('',[])
    start=page.index('<script id="source" type="application/json">')+len('<script id="source" type="application/json">')
    end=page.index('</script>',start)
    data=json.dumps(dict(markdown=markdown,formulas=[asdict(f) for f in formulas]),ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e')
    page=page[:start]+data+page[end:]
    page=page.replace('<script id="source"','<script src="vendor/auto-render.min.js"></script><script id="source"',1)
    start=page.index('const input=');end=page.index('window.mathFinished=true;',start)+len('window.mathFinished=true;')
    script=r"""const input=JSON.parse(document.getElementById('source').textContent),md=window.markdownit({html:false,linkify:false,typographer:false});
md.renderer.rules.image=(tokens,index)=>'<span class="figure-placeholder">原图占位：'+md.utils.escapeHtml(tokens[index].content)+'</span>';
const report=document.getElementById('report');report.innerHTML=md.render(input.markdown);
const walker=document.createTreeWalker(report,NodeFilter.SHOW_TEXT),parts=[];
while(walker.nextNode()){if(!walker.currentNode.parentElement.closest('pre,code,script,style'))parts.push(walker.currentNode.textContent);}
window.markdownVisibleSource=parts.join('');window.autoRenderErrors=[];
renderMathInElement(report,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:true,strict:'error',trust:false,maxExpand:1000,maxSize:100,output:'htmlAndMathml',errorCallback:(message,error)=>window.autoRenderErrors.push(String(error||message))});
for(const node of report.querySelectorAll('.katex-display')){const box=document.createElement('div');box.className='math-block';node.replaceWith(box);box.appendChild(node);}
for(const node of report.querySelectorAll('.katex:not(.katex-display .katex)')){const box=document.createElement('span');box.className='math-inline';node.replaceWith(box);box.appendChild(node);}
window.mathResults=input.formulas.map(f=>({ordinal:f.ordinal,line:f.line,display:f.display,passed:window.autoRenderErrors.length===0}));window.mathFinished=true;"""
    return page[:start]+script+page[end:]


def render_document(document,expected_sha,output,katex_dir,markdown_dir,chromium=None):
    document=Path(document);output=Path(output);katex_dir=Path(katex_dir);markdown_dir=Path(markdown_dir)
    if not expected_sha or digest(document)!=expected_sha:raise ValueError('Final document byte SHA is required')
    text,formulas,inspection=inspect_document(document)
    if inspection['policy_errors']:raise ValueError('\n'.join(inspection['policy_errors']))
    if not formulas:raise ValueError('No formulas found')
    if output.exists():raise FileExistsError('Fresh validation directory required')
    output.mkdir(parents=True);vendor=output/'vendor';vendor.mkdir()
    for src,target in [(katex_dir/'dist/katex.min.js','katex.min.js'),(katex_dir/'dist/katex.min.css','katex.min.css'),
      (markdown_dir/'dist/markdown-it.min.js','markdown-it.min.js'),(katex_dir/'dist/contrib/auto-render.min.js','auto-render.min.js'),(katex_dir/'LICENSE','KATEX-LICENSE.txt'),(markdown_dir/'LICENSE','MARKDOWN-IT-LICENSE.txt')]:shutil.copyfile(src,vendor/target)
    shutil.copytree(katex_dir/'dist/fonts',vendor/'fonts')
    (output/'rendered.html').write_text(html_fixture(text,formulas))
    (output/'markdown-first.html').write_text(markdown_first_fixture(text,formulas))
    write(output/'formulas.json',[asdict(f) for f in formulas])
    from playwright.sync_api import sync_playwright
    errors=[];network=[];results={}
    with sync_playwright() as p:
        env=dict(os.environ);libs=[Path('/tmp/index-subset-browser-libs/unpack/usr/lib/x86_64-linux-gnu'),Path('/tmp/index-subset-browser-libs/unpack/lib/x86_64-linux-gnu')]
        found=[str(d) for d in libs if d.exists()]
        if found:env['LD_LIBRARY_PATH']=':'.join(found+([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
        if chromium is None:
            local=Path('/tmp/index-browser/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell')
            chromium=str(local) if local.exists() else p.chromium.executable_path
        browser=p.chromium.launch(executable_path=str(chromium),headless=True,args=['--no-sandbox'],env=env)
        context=browser.new_context();context.route('http://**/*',lambda route:(network.append(route.request.url),route.abort()))
        context.route('https://**/*',lambda route:(network.append(route.request.url),route.abort()))
        roundtrip=None
        for pipeline,filename,prefix in [('math_first','rendered.html',''),('markdown_first','markdown-first.html','markdown-first-')]:
            results[pipeline]={}
            page=context.new_page();page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('console',lambda message:errors.append(message.text) if message.type=='error' else None)
            page.goto((output/filename).resolve().as_uri(),wait_until='load');page.wait_for_function('window.mathFinished===true')
            page.evaluate('document.fonts.ready');all_results=page.evaluate('window.mathResults')
            if pipeline=='markdown_first':
                roundtrip=validate_markdown_roundtrip(formulas,page.evaluate('window.markdownVisibleSource'))
                assert not page.evaluate('window.autoRenderErrors')
            assert len(all_results)==len(formulas) and all(r['passed'] for r in all_results),all_results
            assert page.locator('.katex').count()==len(formulas)
            assert page.locator('.katex-error,.math-error').count()==0
            assert not page.evaluate('[...document.fonts].some(f=>f.status==="error")')
            assert page.evaluate('document.fonts.check("16px KaTeX_Main")')
            font_status=page.evaluate('({loaded:[...document.fonts].filter(f=>f.status==="loaded").length,unloaded:[...document.fonts].filter(f=>f.status==="unloaded").length,errors:[...document.fonts].filter(f=>f.status==="error").length})')
            for label,width,height in [('desktop',1440,1000),('mobile',390,844)]:
                page.set_viewport_size(dict(width=width,height=height));page.screenshot(path=str(output/(prefix+label+'.png')),full_page=True)
                geometry=page.evaluate('({viewport:innerWidth,scroll:document.documentElement.scrollWidth,scrollableFormulaBoxes:[...document.querySelectorAll(".math-inline,.math-block")].filter(x=>x.scrollWidth>x.clientWidth+1).length})')
                assert geometry['scroll']<=geometry['viewport'],(label,geometry)
                results[pipeline][label]=geometry
        engines=dict(katex=page.evaluate('katex.version'),markdown_it=read(markdown_dir/'package.json')['version'],chromium=browser.version)
        browser.close()
    assert not errors,errors;assert not network,network
    assert digest(document)==expected_sha,'Report changed during validation'
    receipt=dict(passed=True,document_sha256=expected_sha,document=document.name,source_sha256=digest(Path(__file__)),
      formula_count=len(formulas),inline_count=inspection['inline'],display_count=inspection['display'],commands=inspection['commands'],
      engines=engines,render_options=dict(trust=False,strict='error',throwOnError=True,maxExpand=1000,maxSize=100),
      error_nodes=0,browser_errors=errors,network_requests=network,viewports=results,used_math_fonts_ready_without_error=True,font_status=font_status,
      images_replaced_with_labeled_placeholders=True,formulas_unchanged=True,financial_sources_or_results_changed=False,
      pipelines=['math_first','markdown_first'],markdown_roundtrip=roundtrip,
      limitation='Offline KaTeX and this restricted macro policy pass; this is not a guarantee of identical rendering in every Markdown host or ChatGPT client.')
    write(output/'receipt.json',receipt)
    write(output/'manifest.json',dict(passed=True,document_sha256=expected_sha,source_sha256=digest(Path(__file__)),
      files_sha256={str(f.relative_to(output)):digest(f) for f in sorted(output.rglob('*')) if f.is_file()}))
    return receipt


def check_output(document,output):
    mf=read(output/'manifest.json');assert mf['passed'] and mf['document_sha256']==digest(document) and mf['source_sha256']==digest(Path(__file__))
    for name,pin in mf['files_sha256'].items():assert digest(output/name)==pin,name
    print('PASS reader math validation receipt')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['inspect','render','check']:g.add_argument('--'+mode,action='store_true')
    p.add_argument('--document',type=Path,default=DEFAULT_DOCUMENT);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--expected-sha256');p.add_argument('--katex-dir',type=Path,default=Path('/tmp/reader-math-katex/node_modules/katex'))
    p.add_argument('--markdown-it-dir',type=Path,default=Path('/tmp/reader-math-katex/node_modules/markdown-it'));p.add_argument('--chromium')
    a=p.parse_args()
    if a.inspect:
        _,_,result=inspect_document(a.document);print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(2 if result['policy_errors'] else 0)
    elif a.check:check_output(a.document,a.output)
    else:
        try:print(json.dumps(render_document(a.document,a.expected_sha256,a.output,a.katex_dir,a.markdown_it_dir,a.chromium),ensure_ascii=False,indent=2))
        except BaseException:
            import traceback
            if a.output.exists():
                with (a.output/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
