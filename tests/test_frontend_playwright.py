"""
tests/test_frontend_playwright.py
---------------------------------
Phase 6 browser regression tests using Playwright against a local HTTP server
serving frontend/index.html and a controllable local fake FastAPI/HTTP backend.

If Playwright is not installed in the active Python environment, these tests
skip cleanly with the exact install and run commands.
"""

import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import pytest

playwright_sync = pytest.importorskip(
    "playwright.sync_api",
    reason="BLOCKED: playwright is not installed. Run: pip install playwright && playwright install chromium && pytest tests/test_frontend_playwright.py",
)

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = ROOT / "frontend" / "index.html"


class _FakeBackendState:
    def __init__(self) -> None:
        self.stress_mode = "ok"
        self.stress_delay = 0.0
        self.stress_label = "Low"
        self.burnout_mode = "ok"
        self.shap_unavailable = False
        self.note_echo = "<script>alert(1)</script>"


def _start_servers(state: _FakeBackendState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json(200, {"status": "healthy", "models_ready": {"stress": True, "burnout": True}})
                return
            if self.path == "/" or self.path.startswith("/index.html"):
                html = FRONTEND_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/metadata":
                self._send_json(
                    200,
                    {
                        "stress_model": {
                            "model_name": "SVC",
                            "acceptance_status": "ACCEPTED WITH LIMITATIONS",
                            "acceptance_reasons": ["External validation needed."],
                            "metrics": {"cv_f1_mean": 0.9026},
                        },
                        "burnout_model": {
                            "model_name": "DecisionTreeClassifier",
                            "is_exploratory": True,
                            "acceptance_status": "EXPLORATORY",
                            "acceptance_reasons": ["Small sample size (n=90 < 200)."],
                        },
                    },
                )
                return
            if self.path == "/api/user/data":
                self._send_json(
                    200,
                    {
                        "consent": {"consented": False},
                        "assessments": [
                            {
                                "id": 1,
                                "created_utc": "2026-11-30T00:00:00+00:00",
                                "target": "stress",
                                "predicted_label": "Low",
                                "acceptance_status": "ACCEPTED WITH LIMITATIONS",
                                "note": state.note_echo,
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/api/predict/stress":
                if state.stress_delay > 0:
                    time.sleep(state.stress_delay)
                if state.stress_mode == "500":
                    self._send_json(500, {"error": "Internal server error"})
                    return
                if state.stress_mode == "503":
                    self._send_json(503, {"detail": "Model not ready"})
                    return
                self._send_json(
                    200,
                    {
                        "target": "stress",
                        "predicted_label": state.stress_label,
                        "class_probabilities": {"Low": 0.8, "Medium": 0.15, "High": 0.05},
                        "top_factors": [] if state.shap_unavailable else [{"feature": "anxiety_level", "impact": 0.25, "direction": "toward"}],
                        "shap_available": not state.shap_unavailable,
                        "explanation": {"status": "unavailable", "reason": "Explanation unavailable"} if state.shap_unavailable else {"status": "available"},
                        "recommendations": ["Take a short break."],
                        "model_name": "SVC",
                        "acceptance_status": "ACCEPTED WITH LIMITATIONS",
                        "acceptance_reasons": ["External validation needed."],
                        "disclaimer": "Educational screening aid only. Not a diagnosis.",
                    },
                )
                return
            if self.path == "/api/predict/burnout":
                self._send_json(
                    200,
                    {
                        "target": "burnout",
                        "predicted_label": "Moderate",
                        "class_probabilities": {"Low": 0.2, "Moderate": 0.6, "High": 0.2},
                        "top_factors": [],
                        "shap_available": False,
                        "explanation": {"status": "unavailable", "reason": "Explanation unavailable"},
                        "recommendations": ["Take a short break."],
                        "model_name": "DecisionTreeClassifier",
                        "acceptance_status": "EXPLORATORY",
                        "acceptance_reasons": ["Small sample size (n=90 < 200)."],
                        "disclaimer": "Educational screening aid only. Not a diagnosis.",
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_frontend_e2e_regression():
    state = _FakeBackendState()
    server = _start_servers(state)
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with playwright_sync.sync_playwright() as p:
            chromium_path = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
            browser = p.chromium.launch(executable_path=chromium_path)
            page = browser.new_page()
            page.add_init_script(f"window.__API_BASE__ = '{base_url}/api';")
            page.goto(f"{base_url}/index.html")

            # Educational-not-diagnostic notice + metadata rendered
            assert "not" in page.locator("body").inner_text().lower()
            page.wait_for_function("document.getElementById('stressModelBadge').textContent.includes('SVC')")
            assert "EXPLORATORY" in page.locator("#burnoutModelBadge").inner_text()
            page.wait_for_function("document.getElementById('apiStatusText').textContent === 'Online'")

            # Responsive smoke checks across the standard viewport matrix.
            for width, height in [(320, 720), (375, 812), (480, 850), (768, 900), (820, 900), (1024, 900), (1280, 900), (1440, 1000), (1920, 1080)]:
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(50)
                assert page.locator("body").evaluate("el => el.scrollWidth <= window.innerWidth + 1"), f"horizontal overflow at {width}px"
                note_box = page.locator("#saveNoteInput")
                if note_box.count():
                    bounds = note_box.bounding_box()
                    if bounds:
                        assert bounds["x"] >= 0 and bounds["x"] + bounds["width"] <= width + 1, f"note input overflows at {width}px"
            page.set_viewport_size({"width": 1280, "height": 900})

            # Inert user-supplied note text (no script execution / no HTML injection)
            history_html = page.locator("#localHistoryList").inner_html()
            assert "<script>" not in history_html
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in history_html

            # SHAP unavailable still shows prediction with note
            state.shap_unavailable = True
            page.click("#btnPredictStress")
            page.wait_for_selector("#stressResultCard:not(.hidden)")
            assert "Explanation unavailable" in page.locator("#stressShapContainer").inner_text()

            # Failed request after success clears old prediction & shows error
            state.stress_mode = "503"
            page.click("#btnPredictStress")
            page.wait_for_selector("#apiErrorBanner:not(.hidden)")
            assert "hidden" in page.locator("#stressResultCard").get_attribute("class")

            # Out-of-order responses: slow first request, fast second
            state.stress_mode = "ok"
            state.stress_delay = 0.6
            state.stress_label = "Low"
            page.click("#btnPredictStress")
            state.stress_delay = 0.0
            state.stress_label = "High"
            page.click("#btnPredictStress")
            page.wait_for_selector("#stressResultCard:not(.hidden)")
            time.sleep(0.8)
            assert page.locator("#stressBadge").inner_text().strip().upper() == "HIGH"

            browser.close()
    finally:
        server.shutdown()


def test_frontend_has_no_clipped_content_across_breakpoints():
    state = _FakeBackendState()
    server = _start_servers(state)
    base_url = f"http://127.0.0.1:{server.server_port}"
    tailwind_css_file = os.environ.get("TAILWIND_CSS_FILE")
    breakpoints = [320, 375, 639, 640, 767, 768, 1023, 1024, 1279, 1280, 1535, 1536]

    inspect_js = """
    () => {
      const clientWidth = document.documentElement.clientWidth;
      const offenders = [];
      const tablist = document.querySelector('[role="tablist"]');
      const tablistOverflow = tablist ? (tablist.scrollWidth > tablist.clientWidth + 1) : false;

      const isInsideScrollX = (el) => {
        let cur = el.parentElement;
        while (cur && cur !== document.body) {
          const ox = getComputedStyle(cur).overflowX;
          if (ox === 'auto' || ox === 'scroll') return true;
          cur = cur.parentElement;
        }
        return false;
      };

      for (const el of document.body.querySelectorAll('*')) {
        const style = getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden' || style.position === 'fixed') continue;
        const rect = el.getBoundingClientRect();
        if (rect.width === 0 && rect.height === 0) continue;
        if (isInsideScrollX(el)) continue;
        if (rect.right > clientWidth + 1 || rect.left < -1) {
          offenders.push({
            tag: el.tagName.toLowerCase(),
            id: el.id || '',
            cls: (typeof el.className === 'string' ? el.className : '').slice(0, 80),
            left: Math.round(rect.left),
            right: Math.round(rect.right),
            clientWidth,
          });
        }
      }
      return { offenders: offenders.slice(0, 10), tablistOverflow };
    }
    """

    try:
        with playwright_sync.sync_playwright() as p:
            chromium_path = (
                os.environ.get("CHROMIUM_EXECUTABLE")
                or shutil.which("chromium")
                or shutil.which("chromium-browser")
                or shutil.which("google-chrome")
            )
            browser = p.chromium.launch(executable_path=chromium_path)
            page = browser.new_page()
            if tailwind_css_file:
                css_text = Path(tailwind_css_file).read_text(encoding="utf-8")

                def _route_handler(route):
                    url = route.request.url
                    if "cdn.tailwindcss.com" in url or "unpkg.com" in url or "fonts.g" in url:
                        route.fulfill(status=200, content_type="text/javascript", body="")
                    else:
                        route.continue_()

                page.route("**/*", _route_handler)
                page.add_init_script(
                    f"""
                    window.addEventListener('DOMContentLoaded', () => {{
                      const st = document.createElement('style');
                      st.textContent = {json.dumps(css_text)};
                      document.head.appendChild(st);
                    }});
                    """
                )

            page.add_init_script(f"window.__API_BASE__ = '{base_url}/api';")
            for width in breakpoints:
                page.set_viewport_size({"width": width, "height": 900})
                page.goto(f"{base_url}/index.html")
                page.wait_for_function("document.getElementById('apiStatusText').textContent === 'Online'")

                for tab, btn_id, submit_id, card_id in [
                    ("stress", "#tabStressBtn", "#btnPredictStress", "#stressResultCard"),
                    ("burnout", "#tabBurnoutBtn", "#btnPredictBurnout", "#burnoutResultCard"),
                ]:
                    page.click(btn_id)
                    page.click(submit_id)
                    page.wait_for_selector(f"{card_id}:not(.hidden)")
                    page.wait_for_timeout(50)
                    report = page.evaluate(inspect_js)
                    assert not report["tablistOverflow"], f"Tablist horizontal overflow at {width}px ({tab} tab)"
                    assert not report["offenders"], f"Clipped/overflowing elements at {width}px ({tab} tab): {report['offenders']}"

            browser.close()
    finally:
        server.shutdown()
