"""Chromium smoke check of the methods-only v2 shell and preserved old selectors.

No candidate output directories are opened. Serves the public static dashboard.
"""
import argparse
import functools
import hashlib
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run(output):
    if output.exists():
        raise FileExistsError("Browser evidence directory already exists")
    output.mkdir(parents=True)
    shell = json.loads((HERE / "research_v2.json").read_text())
    assert shell["status"] == "WAITING_COMPLETE_RESULTS" and shell["metrics"] is None
    assert shell["development_only"] and not shell["partial_candidate_outcomes_loaded"]
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors, missing = [], []
    combinations = 0
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("response", lambda response: missing.append(response.url) if response.status >= 400 and not response.url.endswith("favicon.ico") else None)
            page.goto(f"http://127.0.0.1:{server.server_port}", wait_until="networkidle")
            page.wait_for_selector('#panel-v2[data-methods-ready="true"]')
            assert page.locator("#tab-v2").get_attribute("aria-selected") == "true"
            assert page.locator("#v2-accounts tbody tr").count() == 12
            assert all(account["id"] in page.locator("#v2-accounts").inner_text() for account in shell["accounts"])
            assert page.locator("#v2-results").is_hidden()
            assert "2025–2026已曝光" in page.locator("#v2-status").inner_text()
            for image in ["v2_methods.png", "v2_feature_correlation.png", "v2_feature_coverage.png"]:
                img = page.locator(f'img[src="{image}"]')
                img.scroll_into_view_if_needed(); img.evaluate("node=>node.decode()")
                assert img.evaluate("node=>node.naturalWidth>0")
                assert len(img.locator("xpath=../following-sibling::figcaption").inner_text()) > 35
            # V1 final remains a separate, fully functional historical view.
            page.click("#tab-final")
            assert page.locator("#panel-final").is_visible()
            assert page.locator("#panel-final").get_attribute("data-final-ready") == "true"
            assert "0.779755" in page.locator("#final-status").inner_text()
            for identifier in page.locator("select").evaluate_all("nodes=>nodes.map(node=>node.id)"):
                for value in page.locator("#"+identifier+" option").evaluate_all("nodes=>nodes.filter(node=>!node.disabled).map(node=>node.value)"):
                    page.select_option("#"+identifier, value, force=True)
                    combinations += 1
            assert page.locator("#error").is_hidden()
            for tab in page.locator('[role="tab"]').evaluate_all("nodes=>nodes.map(node=>node.id)"):
                page.click("#"+tab)
                panel = page.locator("#"+tab).get_attribute("aria-controls")
                assert page.locator("#"+panel).is_visible()
            page.click("#tab-v2"); page.locator("#panel-v2").scroll_into_view_if_needed()
            page.screenshot(path=str(output / "desktop.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            page.screenshot(path=str(output / "mobile.png"))
            page.click("#tab-final")
            assert page.locator("#panel-final").is_visible()
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            browser.close()
        assert not errors and not missing, (errors, missing)
        report = dict(passed=True, methods_only=True, candidate_results_loaded=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            shell_sha256=hashlib.sha256((HERE / "research_v2.json").read_bytes()).hexdigest(),
            accounts=12, preserved_selector_options=combinations, javascript_errors=errors,
            failed_requests=missing, viewports=[1440, 390])
        (output / "receipt.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2))
    finally:
        server.shutdown(); server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
