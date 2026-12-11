"""Actual Chromium smoke check of common-risk/coherent and preserved dashboard selectors.

Requires Playwright and a matching Chromium install. Serves only this public static
folder on an ephemeral localhost port; writes screenshots/report under --output.
"""
import argparse
import functools
import json
from pathlib import Path
import threading
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
PERIODS=['development','common_2021_2024','2020','2021','2022','2023','2024']
EFFECTS=['source_parent','robustness','old_baseline','all']

class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    evidence=json.loads((HERE/'evidence.json').read_text());data=evidence['full_history']['consensus'];new=evidence['full_history']['coherent'];assert data and new
    server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(HERE)))
    threading.Thread(target=server.serve_forever,daemon=True).start();errors=[];missing=[];combinations=0;old_combinations=0;coherent_combinations=0
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(args=['--no-sandbox','--disable-dev-shm-usage'])
            page=browser.new_page(viewport={'width':1440,'height':1100})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('response',lambda response:missing.append(response.url) if response.status>=400 and not response.url.endswith('favicon.ico') else None)
            page.goto(f'http://127.0.0.1:{server.server_port}',wait_until='networkidle');page.wait_for_selector('#headline .stat')
            assert '2.167' in page.locator('#headline').inner_text() and page.locator('#error').is_hidden()
            page.click('#tab-enhancement')
            assert '保留纪录' in page.locator('#headline').inner_text()
            assert '未超过' in page.locator('#coherent-status').inner_text()
            effects=['risk_only','mean_alpha','coherent_penalty','uncertainty_set','coherent_source','old_baseline','all']
            for window in PERIODS:
                page.select_option('#coherent-window',window)
                assert page.locator('#coherent-results tbody tr').count()==11
                assert all(label in page.locator('#coherent-results').inner_text() for label in ['共同风险保幅度','共同风险融合立方','整向量 coherent','原等权 mean','原逐股 box','旧三因子'])
                for effect in effects:
                    page.select_option('#coherent-effect',effect)
                    for block in ['20','60']:
                        page.select_option('#coherent-block',block)
                        expected=[r for r in new['paired'] if r['window']==window and str(r['block_sessions'])==block and (effect=='all' or r['effect']==effect)]
                        assert page.locator('#coherent-increments tbody tr').count()==len(expected)
                        actual=page.locator('#coherent-increments').inner_text()
                        for record in expected:
                            assert f"{float(record['holm36_ir']):.6f}" in actual
                            assert f"{float(record['holm36_net']):.6f}" in actual
                        if len(window)==4:assert '年度仅作描述' in actual
                        assert 'NaN' not in actual and 'undefined' not in actual
                        coherent_combinations+=1
                assert page.locator('#coherent-cumulative tbody tr').count()==(6 if len(window)>4 else 0)
            for span in ['20','252']:
                page.select_option('#coherent-trailing',span)
                assert page.locator('#coherent-rolling tbody tr').count()==11
                text=page.locator('#coherent-rolling').inner_text()
                assert ('961' if span=='252' else '1193') in text
            for window in PERIODS:
                page.select_option('#consensus-window',window)
                assert page.locator('#consensus-results tbody tr').count()==9
                assert all(label in page.locator('#consensus-results').inner_text() for label in ['固定等权','逐股 box','保幅度源','融合立方源','旧三因子'])
                for effect in EFFECTS:
                    page.select_option('#consensus-effect',effect)
                    for block in ['20','60']:
                        page.select_option('#consensus-block',block)
                        expected=[r for r in data['paired'] if r['window']==window and str(r['block_sessions'])==block and (effect=='all' or r['effect']==effect)]
                        assert page.locator('#consensus-increments tbody tr').count()==len(expected)
                        actual=page.locator('#consensus-increments').inner_text()
                        for record in expected:
                            assert f"{float(record['holm28_ir']):.6f}" in actual
                            assert f"{float(record['holm28_net']):.6f}" in actual
                        if len(window)==4:assert '年度仅作描述' in actual
                        combinations+=1
                assert page.locator('#consensus-cumulative tbody tr').count()==(4 if len(window)>4 else 0)
            for span in ['20','252']:
                page.select_option('#consensus-trailing',span)
                assert page.locator('#consensus-rolling tbody tr').count()==9
            # Preserve the complete previous fast study, including its unfavorable block sensitivity.
            for window in PERIODS:
                page.select_option('#fast-window',window)
                assert page.locator('#fast-results tbody tr').count()==5 and page.locator('#fast-forward tbody tr').count()==8
                for reference in ['parent','old']:
                    page.select_option('#fast-reference',reference)
                    for block in ['20','60']:
                        page.select_option('#fast-block',block)
                        assert page.locator('#fast-increments tbody tr').count()==(4 if len(window)>4 else 0)
                        old_combinations+=1
            for span in ['20','252']:
                page.select_option('#fast-trailing',span)
                assert page.locator('#fast-rolling tbody tr').count()==7
            # Exercise every other selector as well; hidden historical panels are intentional.
            selector_options=0
            skip={'coherent-window','coherent-effect','coherent-block','coherent-trailing','consensus-window','consensus-effect','consensus-block','consensus-trailing','fast-window','fast-reference','fast-block','fast-trailing'}
            for identifier in page.locator('select').evaluate_all('(nodes)=>nodes.map(n=>n.id)'):
                if identifier in skip:continue
                values=page.locator('#'+identifier+' option').evaluate_all('(nodes)=>nodes.filter(n=>!n.disabled).map(n=>n.value)')
                for value in values:
                    page.select_option('#'+identifier,value,force=True);selector_options+=1
            for image in ['coherent_attribution.png','coherent_wealth.png','coherent_risk.png','consensus_wealth.png','consensus_risk.png','fast_risk_wealth.png','fast_risk_paths.png']:
                img=page.locator(f'img[src="{image}"]');img.scroll_into_view_if_needed();img.evaluate('(node)=>node.decode()')
                assert img.evaluate('(node)=>node.naturalWidth>0')
            assert page.locator('#risk-results tbody tr').count()==5 and page.locator('#shape-results tbody tr').count()==5
            page.select_option('#consensus-window','development');page.select_option('#consensus-effect','source_parent');page.select_option('#consensus-block','20');page.select_option('#consensus-trailing','252')
            page.select_option('#coherent-window','development');page.select_option('#coherent-effect','risk_only');page.select_option('#coherent-block','20');page.select_option('#coherent-trailing','252')
            page.locator('#coherent-title').scroll_into_view_if_needed();page.screenshot(path=str(output/'desktop.png'))
            page.set_viewport_size({'width':390,'height':844});page.locator('#coherent-title').scroll_into_view_if_needed()
            assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            page.screenshot(path=str(output/'mobile.png'))
            assert not errors,errors
            assert not missing,missing
            browser.close()
        report=dict(passed=True,actual_browser='Chromium through Playwright',coherent_combinations=coherent_combinations,preserved_consensus_combinations=combinations,preserved_fast_combinations=old_combinations,other_selector_options_exercised=selector_options,coherent_and_control_accounts_visible=11,annual_confidence_intervals_invented=False,both_blocks_and_both_source_parents=True,rolling_windows=[20,252],desktop_mobile=True,javascript_errors=errors,missing_public_resources=missing,private_inputs_opened=0)
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:server.shutdown();server.server_close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('/tmp/index-coherent-browser-check'));a=p.parse_args();run(a.output)
