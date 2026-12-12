"""Render Mermaid source to SVG; keep .mmd and draw.io nodes editable.

Requires Playwright and a local mermaid/dist/mermaid.min.js installation.
Browser/font paths are command-line options, not research dependencies.
"""
import argparse,asyncio,base64,json,hashlib
from pathlib import Path
from playwright.async_api import async_playwright
ROOT=Path(__file__).resolve().parents[1]

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(condition,message):
    if not condition:raise ValueError(message)


async def render(args):
    root=ROOT/'docs/diagrams/reader_v106';records=[]
    async with async_playwright() as p:
        options=dict(headless=True,args=['--no-sandbox'])
        if args.browser:options['executable_path']=str(args.browser)
        browser=await p.chromium.launch(**options)
        page=await browser.new_page(viewport={'width':1400,'height':1100},device_scale_factor=1.5)
        await page.set_content('<html lang="zh-CN"><meta charset="utf-8"><body></body></html>')
        if args.font:
            encoded=base64.b64encode(args.font.read_bytes()).decode()
            await page.add_style_tag(content="@font-face{font-family:'Noto Sans CJK SC';src:url(data:font/otf;base64,"+encoded+")} body{font-family:'Noto Sans CJK SC',sans-serif}")
            await page.evaluate("document.fonts.load('16px \"Noto Sans CJK SC\"')")
        await page.add_script_tag(path=str(args.mermaid_js))
        await page.evaluate("""mermaid.initialize({startOnLoad:false,securityLevel:'strict',theme:'base',look:'classic',themeCSS:'.node rect,.cluster rect{filter:none!important;}',
          fontFamily:'Noto Sans CJK SC, Microsoft YaHei, sans-serif',
          themeVariables:{fontSize:'15px',primaryColor:'#F4F7FA',primaryTextColor:'#263745',
            primaryBorderColor:'#9BAFC1',lineColor:'#71889C',clusterBkg:'#FFFFFF',clusterBorder:'#CCD7E0'},
          flowchart:{htmlLabels:true,nodeSpacing:20,rankSpacing:28,padding:12,curve:'linear'}})""")
        for name in ['workflow','timing']:
            source=root/f'{name}.mmd';code=source.read_text()
            result=await page.evaluate("async ([name,code])=>await mermaid.render('flow_'+name,code)",[name,code])
            svg=result['svg'];require('<svg' in svg and 'Syntax error' not in svg,'Invalid Mermaid output')
            (root/f'{name}.svg').write_text(svg)
            await page.locator('body').evaluate('(el,svg)=>el.innerHTML=svg',svg)
            await page.locator('svg').screenshot(path=str(root/f'{name}.png'))
            records.append(dict(name=name,source_sha256=sha256(source),svg_sha256=sha256(root/f'{name}.svg'),
                nodes=await page.locator('svg .node').count(),bounds=await page.locator('svg').bounding_box()))
        await browser.close()
    b=ROOT/'data/processed/a_share_reader_report_v106'
    (b/'diagram_render_validation.json').write_text(json.dumps(dict(status='PASS',diagrams=records),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(records,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mermaid-js',type=Path,required=True);p.add_argument('--browser',type=Path);p.add_argument('--font',type=Path)
    asyncio.run(render(p.parse_args()))
