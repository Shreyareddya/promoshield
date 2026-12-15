"""Phase 17: Live End-to-End Playwright Browser Verification.

Serves the built React frontend (frontend/dist, VITE_USE_MOCKS=false) alongside the
live FastAPI router (/api) on a local ephemeral port and drives a real browser
through the full Triage -> SSE Investigation -> Cytoscape -> Human Review -> Audit workflow.
"""

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from playwright.sync_api import sync_playwright

import src.api.runtime_store as runtime_store
from src.api.live_router import live_router


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_e2e_app(dist_dir: Path) -> FastAPI:
    e2e_app = FastAPI(title="PromoShield E2E Test Server")
    e2e_app.include_router(live_router, prefix="/api")

    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        e2e_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @e2e_app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        candidate = dist_dir / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(dist_dir / "index.html"))

    return e2e_app


def _launch_browser(playwright):
    for channel in ("msedge", "chrome", None):
        try:
            if channel:
                return playwright.chromium.launch(channel=channel, headless=True)
            return playwright.chromium.launch(headless=True)
        except Exception:
            continue
    raise RuntimeError("No Chromium/Edge/Chrome browser binary available for Playwright.")


def test_e2e_triage_investigation_cytoscape_review_workflow(tmp_path, monkeypatch):
    dist_dir = Path("frontend/dist")
    if not (dist_dir / "index.html").exists():
        pytest.skip("frontend/dist/index.html not present")

    # Isolate runtime state writes during E2E test
    monkeypatch.setattr(runtime_store, "RUNTIME_STATE_PATH", tmp_path / "runtime_state.json")

    port = _find_free_port()
    e2e_app = _build_e2e_app(dist_dir)
    config = uvicorn.Config(e2e_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    # Wait for server readiness
    for _ in range(40):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.15)

    console_errors = []
    try:
        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda err: console_errors.append(str(err)))

            # 1. Overview page renders live model metadata & supports 2-theme switching
            page.goto(f"{base_url}/", wait_until="networkidle")
            page.get_by_text("PromoShield").first.wait_for(timeout=15000)

            # Verify default Soft Pearl (Midnight Teal) theme and switch across Ink Navy and Smokey Gray
            assert page.locator("html").get_attribute("data-theme") == "midnight-teal"
            page.wait_for_function("() => getComputedStyle(document.body).backgroundColor === 'rgb(244, 239, 230)'")
            teal_bg = page.evaluate("getComputedStyle(document.body).backgroundColor")

            page.get_by_test_id("theme-option-ink-navy").click()
            assert page.locator("html").get_attribute("data-theme") == "ink-navy"
            page.wait_for_function("() => getComputedStyle(document.body).backgroundColor === 'rgb(14, 24, 59)'")
            navy_bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
            assert teal_bg != navy_bg, f"Expected different background colors, got {teal_bg} vs {navy_bg}"

            page.get_by_test_id("theme-option-smokey-gray").click()
            assert page.locator("html").get_attribute("data-theme") == "smokey-gray"
            page.wait_for_function("() => getComputedStyle(document.body).backgroundColor === 'rgb(47, 52, 61)'")
            gray_bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
            assert gray_bg not in (teal_bg, navy_bg), f"Expected distinct Smokey Gray background, got {gray_bg}"

            # Verify persistence across reload, then restore default
            page.reload(wait_until="networkidle")
            assert page.locator("html").get_attribute("data-theme") == "smokey-gray"
            page.get_by_test_id("theme-option-midnight-teal").click()

            # 2. Triage Queue loads live Phase 16 batch rankings & dispatches Investigation
            page.goto(f"{base_url}/triage", wait_until="networkidle")
            page.get_by_text("Batch Collusion Triage").wait_for(timeout=15000)
            first_investigate_btn = page.get_by_role("button", name="Investigate").first
            first_investigate_btn.wait_for(timeout=20000)
            first_investigate_btn.click()

            # 3. Investigation Page streams live SSE steps & Critic PASS verdict
            page.wait_for_url("**/investigate**", timeout=10000)
            page.get_by_text("Multi-Agent Investigation Engine").wait_for(timeout=10000)
            page.get_by_text("Critic / Verifier Agent").wait_for(timeout=45000)
            page.get_by_text("PASS", exact=False).first.wait_for(timeout=45000)

            # 4. Community Explorer renders live Cytoscape.js graph canvas
            page.goto(f"{base_url}/communities?id=3257614", wait_until="networkidle")
            page.locator("canvas").first.wait_for(timeout=20000)
            assert page.locator("canvas").count() >= 1

            # 5. Human Review Queue receives the investigated case and submits binding decision
            page.goto(f"{base_url}/review-queue", wait_until="networkidle")
            page.get_by_text("Human-in-the-Loop Review Queue").wait_for(timeout=15000)
            note_input = page.get_by_placeholder("Optional analyst rationale / audit note...").first
            note_input.wait_for(timeout=15000)
            note_input.fill("Playwright E2E verified restriction")
            page.get_by_role("button", name="Enforce Restriction").first.click()
            page.get_by_text("updated to APPROVED", exact=False).wait_for(timeout=15000)

            # 6. Drift Monitoring & Audit Log show live ADWIN alerts and review decision
            page.goto(f"{base_url}/monitoring", wait_until="networkidle")
            page.get_by_text("River ADWIN", exact=False).first.wait_for(timeout=15000)

            page.goto(f"{base_url}/audit-log", wait_until="networkidle")
            page.get_by_text("submit_review_decision", exact=False).first.wait_for(timeout=15000)

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert len(console_errors) == 0, f"Uncaught page errors detected: {console_errors}"
