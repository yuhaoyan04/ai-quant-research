"""Actual Chromium check of complete v2 results plus every preserved legacy selector."""
import argparse
import functools
import hashlib
import json
import threading
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
GROUPS={'all':15,'horizon':2,'alpha':4,'features':2,'learner':2,'ensemble':5,'prior':3,'risk':2}


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    packet=json.loads((HERE/'research_v2.json').read_text())
    assert packet['status']=='COMPLETE_DEVELOPMENT_RESULTS' and packet['all_accounts_complete']
    assert packet['development_only'] and not packet['independent_holdout_available']
    assert len(packet['accounts'])==16 and len(packet['metrics'])==90
    server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(HERE)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    errors=[];missing=[];metric_combinations=paired_combinations=risk_combinations=old_options=0
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(args=['--no-sandbox','--disable-dev-shm-usage'])
            page=browser.new_page(viewport={'width':1440,'height':1100})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('response',lambda r:missing.append(r.url) if r.status>=400 and not r.url.endswith('favicon.ico') else None)
            page.goto(f'http://127.0.0.1:{server.server_port}',wait_until='networkidle')
            page.wait_for_selector('#panel-v2[data-results-ready="true"]')
            assert page.locator('#tab-v2').get_attribute('aria-selected')=='true'
            assert page.locator('#v2-accounts tbody tr').count()==16
            assert '0.7798' in page.locator('#v2-status').inner_text()
            assert '不构成v2新独立验证' in page.locator('#v2-status').inner_text()
            for window in ['full','2020','2021','2022','2023','2024']:
                page.select_option('#v2-window',window)
                for group,count in GROUPS.items():
                    page.select_option('#v2-family',group)
                    assert page.locator('#v2-metrics tbody tr').count()==count
                    actual=page.locator('#v2-metrics').inner_text()
                    assert 'NaN' not in actual and 'undefined' not in actual
                    if group=='all':
                        for row in [x for x in packet['metrics'] if x['window']==window]:
                            assert f"{float(row['active_ir']):.4f}" in actual
                            assert f"{100*float(row['realized_annual_te']):.4f}%" in actual
                    if window!='full':assert '年度仅作描述' in page.locator('#v2-paired').inner_text()
                    metric_combinations+=1
            page.select_option('#v2-window','full');page.select_option('#v2-family','all')
            for reference in page.locator('#v2-reference option').evaluate_all('nodes=>nodes.map(n=>n.value)'):
                page.select_option('#v2-reference',reference)
                for block in ['20','60']:
                    page.select_option('#v2-block',block)
                    expected=[r for r in packet['paired'] if r['reference']==reference and str(r['block_sessions'])==block]
                    assert page.locator('#v2-paired tbody tr').count()==len(expected)
                    for family in page.locator('#v2-holm option').evaluate_all('nodes=>nodes.map(n=>n.value)'):
                        page.select_option('#v2-holm',family)
                        text=page.locator('#v2-paired').inner_text()
                        for row in expected:
                            for suffix in ['_net','_delta_ir']:
                                value=row.get(family+suffix)
                                if value is not None:assert f'{float(value):.6f}' in text
                        assert 'NaN' not in text and 'undefined' not in text
                        paired_combinations+=1
            for group,count in GROUPS.items():
                page.select_option('#v2-family',group)
                for span in ['20','252']:
                    page.select_option('#v2-trailing',span)
                    assert page.locator('#v2-risk-table tbody tr').count()==count
                    assert ('961' if span=='252' else '1193') in page.locator('#v2-risk-table').inner_text()
                    risk_combinations+=1
            page.select_option('#v2-family','all')
            assert page.locator('#v2-bridge-table tbody tr').count()==15
            assert page.locator('#v2-audit-table tbody tr').count()==4
            for name in packet['figures']:
                image=page.locator(f'img[src="{name}"]');image.scroll_into_view_if_needed()
                image.evaluate('node=>node.decode()');assert image.evaluate('node=>node.naturalWidth>0')
                assert len(image.locator('xpath=../following-sibling::figcaption').inner_text())>40
            # Preserve the v1 negative final result and every historical selector.
            page.click('#tab-final')
            assert '0.779755' in page.locator('#final-status').inner_text()
            for identifier in page.locator('select').evaluate_all('nodes=>nodes.map(n=>n.id)'):
                if identifier.startswith('v2-'):continue
                values=page.locator('#'+identifier+' option').evaluate_all('nodes=>nodes.filter(n=>!n.disabled).map(n=>n.value)')
                for value in values:page.select_option('#'+identifier,value,force=True);old_options+=1
            assert page.locator('#error').is_hidden()
            for tab in page.locator('[role="tab"]').evaluate_all('nodes=>nodes.map(n=>n.id)'):
                page.click('#'+tab)
                panel=page.locator('#'+tab).get_attribute('aria-controls')
                assert page.locator('#'+panel).is_visible()
            page.click('#tab-v2');page.select_option('#v2-family','all');page.select_option('#v2-window','full')
            page.locator('#panel-v2').scroll_into_view_if_needed();page.screenshot(path=str(output/'desktop.png'))
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            page.screenshot(path=str(output/'mobile.png'))
            page.click('#tab-final');assert page.locator('#panel-final').is_visible()
            assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            browser.close()
        assert not errors and not missing,(errors,missing)
        r=dict(passed=True,development_only=True,accounts=16,metrics=90,
            metric_combinations=metric_combinations,paired_combinations=paired_combinations,
            rolling_combinations=risk_combinations,preserved_legacy_selector_options=old_options,
            viewports=[1440,390],javascript_errors=errors,failed_requests=missing,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            dashboard_payload_sha256=hashlib.sha256((HERE/'research_v2.json').read_bytes()).hexdigest())
        (output/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
        print(json.dumps(r,indent=2))
    finally:
        server.shutdown();server.server_close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)
