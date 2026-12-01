#!/usr/bin/env python3
"""
Mandatory End-to-End Playwright Verification for HyphAeon Dual-Density Workbench.
Asserts zero console.error / pageerror, live ONNX WASM inference, TN93 WASM,
in-memory parameter tuning + delta pill, faceted search, keyboard triage,
Digital DMS, zero horizontal overflow, and saves desktop & laptop screenshots.
"""

import http.server
import os
import socketserver
import threading
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

DOCS_DIR = Path("/Users/sergei/Projects/HyphAeon/docs")
SHOT_DIR = Path("/Users/sergei/.gemini/antigravity-cli/brain/b91d0480-259f-46f3-a1ba-5260b96b9b2e/scratch/e2e_shots")
SHOT_DIR.mkdir(parents=True, exist_ok=True)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DOCS_DIR), **kwargs)

    def end_headers(self):
        # Ensure proper MIME types for .wasm and .mjs
        super().end_headers()

    def log_message(self, format, *args):
        pass


QuietHandler.extensions_map.update({
    ".wasm": "application/wasm",
    ".mjs": "application/javascript",
    ".js": "application/javascript",
    ".json": "application/json",
    ".onnx": "application/octet-stream",
})


def start_server():
    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def wait_for_inference_done(page, timeout_ms=90000):
    # Wait until progress banner is hidden AND telemetry shows 'codons/s'
    page.wait_for_function(
        """() => {
            const b = document.getElementById('progress-banner');
            const t = document.getElementById('telemetry-readout')?.textContent || '';
            return b && b.classList.contains('hidden') && t.includes('codons/s');
        }""",
        timeout=timeout_ms,
    )


def main():
    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}/index.html"
    errors = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: errors.append(f"CONSOLE {msg.type}: {msg.text}")
                if msg.type == "error"
                and "ERR_FAILED" not in msg.text
                and "Access-Control-Allow-Origin" not in msg.text
                and "CORS policy" not in msg.text
                else None,
            )
            page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))

            # 1. Load Guided mode (?mode=guided)
            print("[1] Loading ?mode=guided (Bat OAS1 live ONNX WASM)...")
            page.goto(f"{base_url}?mode=guided", wait_until="domcontentloaded")
            wait_for_inference_done(page)

            telemetry = page.locator("#telemetry-readout").inner_text()
            print("    Telemetry:", telemetry)
            assert "bat_oas1" in page.locator("#pack-select").input_value()
            assert "general.onnx" in telemetry

            # Check zero horizontal overflow in Guided desktop
            overflow_guided = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert not overflow_guided, "Horizontal overflow detected in Guided desktop view"
            page.screenshot(path=str(SHOT_DIR / "01_guided_desktop_1440.png"), full_page=False)

            # Narrow laptop viewport check in Guided mode
            page.set_viewport_size({"width": 1280, "height": 800})
            time.sleep(0.2)
            overflow_guided_laptop = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert not overflow_guided_laptop, "Horizontal overflow detected in Guided 1280x800 view"
            page.screenshot(path=str(SHOT_DIR / "02_guided_laptop_1280.png"), full_page=False)

            # 2. Switch to Pro Workbench mode via `m` keyboard shortcut (zero reload!)
            print("[2] Switching to Pro Workbench via `m` shortcut...")
            page.set_viewport_size({"width": 1440, "height": 900})
            page.keyboard.press("m")
            page.wait_for_function("document.body.classList.contains('mode-pro')")
            assert "mode=pro" in page.url
            overflow_pro = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert not overflow_pro, "Horizontal overflow detected in Pro Workbench 1440x900"

            # Verify cohort table populated
            row_count = page.locator("#cohort-tbody tr").count()
            print(f"    Cohort Matrix rows rendered: {row_count}")
            assert row_count > 100, f"Expected >100 codon rows, got {row_count}"

            # 3. Live parameter tuning -> Delta Pill update without reload
            print("[3] Testing live parameter tuning & Delta Pill...")
            page.locator('#ribbon-presets [data-preset="sensitive"]').click()
            page.wait_for_function(
                """() => {
                    const el = document.getElementById('delta-pill');
                    return el && !el.classList.contains('clean') && el.textContent.includes('changed');
                }""",
                timeout=10000,
            )
            delta_text = page.locator("#delta-pill").inner_text()
            print("    Delta pill after Sensitive preset:", delta_text)

            # Screenshot Pro Workbench with active Delta pill
            page.screenshot(path=str(SHOT_DIR / "03_workbench_desktop_1440.png"), full_page=False)

            # Narrow laptop viewport check in Pro Workbench
            page.set_viewport_size({"width": 1280, "height": 800})
            time.sleep(0.2)
            overflow_pro_laptop = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert not overflow_pro_laptop, "Horizontal overflow detected in Pro Workbench 1280x800"
            page.screenshot(path=str(SHOT_DIR / "04_workbench_laptop_1280.png"), full_page=False)
            page.set_viewport_size({"width": 1440, "height": 900})

            # Reset parameters via `r` shortcut
            page.keyboard.press("r")
            page.wait_for_function(
                "() => document.getElementById('delta-pill')?.classList.contains('clean')",
                timeout=10000,
            )
            print("    Reset (`r`) restored:", page.locator("#delta-pill").inner_text())

            # 4. Faceted filter + Search + Keyboard triage (j / ArrowDown)
            print("[4] Testing faceted filter, search, and j/k row triage...")
            page.locator('#pro-filter-pills [data-facet="SELECTED"]').click()
            sel_count = page.locator("#cohort-tbody tr").count()
            print(f"    Filtered to SELECTED: {sel_count} rows")
            page.locator('#pro-filter-pills [data-facet="all"]').click()

            # Focus search via `/`
            page.keyboard.press("/")
            page.keyboard.type("c.1")
            time.sleep(0.15)
            search_count = page.locator("#cohort-tbody tr").count()
            print(f"    Search 'c.1' matched {search_count} rows")
            assert 0 < search_count < row_count
            page.keyboard.press("Escape")
            time.sleep(0.15)

            # Triage via ArrowDown and confirm Inspector active codon changes
            before_coord = page.locator("#coord-readout").inner_text()
            page.keyboard.press("ArrowDown")
            time.sleep(0.15)
            after_coord = page.locator("#coord-readout").inner_text()
            print("    Before ArrowDown:", before_coord[:60])
            print("    After ArrowDown: ", after_coord[:60])
            assert before_coord != after_coord, "Inspector coord readout did not update on ArrowDown"

            # 5. Live on-demand Digital DMS (19 mutants via ONNX WASM)
            print("[5] Running live 19-mutant Digital DMS on active site...")
            page.locator("#btn-inspect-dms").click()
            page.wait_for_selector(".dms-grid .dms-cell", timeout=45000)
            dms_cells = page.locator(".dms-grid .dms-cell").count()
            print(f"    Digital DMS cells rendered: {dms_cells}")
            assert dms_cells == 19, f"Expected 19 DMS mutant cells, got {dms_cells}"

            # 6. Load H5N1 HA Temporal pack (tests general.onnx + Temporal Waves!)
            print("[6] Switching pack to H5N1 HA Temporal (Temporal Waves)...")
            page.select_option("#pack-select", "h5n1_ha")
            wait_for_inference_done(page, timeout_ms=120000)
            h5_tel = page.locator("#telemetry-readout").inner_text()
            print("    H5N1 Telemetry:", h5_tel)
            assert "· 0 selected" not in h5_tel, f"Expected >0 selected sites on H5N1 HA, got: {h5_tel}"
            h5_banner = page.locator("#module-context-banner").inner_text()
            print("    H5N1 Temporal Banner:", h5_banner.replace("\n", " | "))
            assert "dated" in h5_banner.lower(), f"Expected dated sequences parsed in H5N1 Temporal banner, got: {h5_banner}"
            page.screenshot(path=str(SHOT_DIR / "05_workbench_temporal_h5n1.png"), full_page=False)

            # 7. Load Rhodopsin Marine PhyloWAS pack (tests PhyloWAS/PARS!)
            print("[7] Switching pack to Rhodopsin Marine PhyloWAS...")
            page.select_option("#pack-select", "rho_marine")
            wait_for_inference_done(page, timeout_ms=120000)
            rho_tel = page.locator("#telemetry-readout").inner_text()
            rho_banner = page.locator("#module-context-banner").inner_text()
            print("    RHO Telemetry (N_max=256):", rho_tel)
            print("    RHO PhyloWAS Banner:", rho_banner.replace("\n", " | "))
            assert "· 0 selected" not in rho_tel, f"Expected >0 selected sites on RHO, got: {rho_tel}"
            assert "faith's pd" in rho_tel.lower(), f"Expected Faith's PD downsampling note on RHO, got: {rho_tel}"
            assert "fg /" in rho_banner.lower(), f"Expected PhyloWAS fg/bg counts, got: {rho_banner}"
            page.screenshot(path=str(SHOT_DIR / "06_workbench_phylowas_rho.png"), full_page=False)

            print("[7a] Tuning N_max -> 128 (fast) on Rhodopsin...")
            page.select_option("#param-maxspecies", "128")
            wait_for_inference_done(page, timeout_ms=120000)
            rho_128 = page.locator("#telemetry-readout").inner_text()
            print("    RHO Telemetry (N_max=128):", rho_128)
            assert "128/" in rho_128, f"Expected 128/N downsampled readout, got: {rho_128}"
            page.select_option("#param-maxspecies", "256")
            wait_for_inference_done(page, timeout_ms=120000)

            # 7b. Verify topology-only tree packs (Camelid VHH + HIV-1 RT -> automatic veg/tn93 WASM!)
            print("[7b] Switching pack to Camelid VHH (topology-only tree -> veg/tn93 WASM)...")
            page.select_option("#pack-select", "camelid")
            wait_for_inference_done(page, timeout_ms=120000)
            cam_tel = page.locator("#telemetry-readout").inner_text()
            print("    Camelid Telemetry:", cam_tel)
            assert "tn93" in cam_tel.lower() and "· 0 selected" not in cam_tel, f"Expected tn93 + >0 selected for Camelid, got: {cam_tel}"

            print("[7c] Switching pack to HIV-1 RT (general.onnx + topology-only tree -> veg/tn93 WASM + Epistasis!)...")
            page.select_option("#pack-select", "hiv1_rt")
            wait_for_inference_done(page, timeout_ms=120000)
            hiv_tel = page.locator("#telemetry-readout").inner_text()
            hiv_epi = page.locator("#tab-count-epistasis").inner_text()
            print("    HIV-1 RT Telemetry:", hiv_tel, "| Epistasis:", hiv_epi)
            assert "tn93" in hiv_tel.lower() and "· 0 selected" not in hiv_tel, f"Expected tn93 + >0 selected for HIV-1 RT, got: {hiv_tel}"
            page.screenshot(path=str(SHOT_DIR / "07_workbench_hiv1_rt.png"), full_page=False)

            # Verify facet pills actually filter in BOTH Workbench and Guided modes on HIV-1 RT!
            page.locator('#pro-filter-pills [data-facet="SELECTED"]').click()
            hiv_sel_rows = page.locator("#cohort-tbody tr").count()
            page.locator('#pro-filter-pills [data-facet="SUGGESTIVE"]').click()
            hiv_sug_rows = page.locator("#cohort-tbody tr").count()
            page.locator('#pro-filter-pills [data-facet="SECTOR"]').click()
            hiv_sec_rows = page.locator("#cohort-tbody tr").count()
            print(f"    HIV-1 RT Workbench facets -> Selected:{hiv_sel_rows} Suggestive:{hiv_sug_rows} InSector:{hiv_sec_rows}")
            assert hiv_sel_rows > 0 and hiv_sug_rows > 0 and hiv_sec_rows > 0 and hiv_sel_rows != hiv_sug_rows

            # Toggle to Guided mode on HIV-1 RT and verify Guided facet pills also change cards!
            page.keyboard.press("m")
            page.wait_for_function("document.body.classList.contains('mode-guided')")
            page.locator('#guided-filter-strip [data-facet="all"]').click()
            guided_all_heading = page.locator("#guided-list-heading").inner_text()
            page.locator('#guided-filter-strip [data-facet="SELECTED"]').click()
            guided_sel_heading = page.locator("#guided-list-heading").inner_text()
            guided_sel_cards = page.locator("#guided-cards-list .guided-card").count()
            page.locator('#guided-filter-strip [data-facet="ARTIFACT"]').click()
            guided_art_text = page.locator("#guided-cards-list").inner_text()
            print(f"    HIV-1 RT Guided facets -> All:'{guided_all_heading}' | Selected:'{guided_sel_heading}' ({guided_sel_cards} cards) | Artifact:'{guided_art_text[:40]}'")
            assert guided_all_heading != guided_sel_heading and guided_sel_cards > 0 and "No codons match" in guided_art_text
            page.locator('#guided-filter-strip [data-facet="all"]').click()
            page.keyboard.press("m")
            page.wait_for_function("document.body.classList.contains('mode-pro')")

            print("[7d] Switching pack to Mammalian Smc6...")
            page.select_option("#pack-select", "smc6")
            wait_for_inference_done(page, timeout_ms=120000)
            smc_tel = page.locator("#telemetry-readout").inner_text()
            print("    Smc6 Telemetry:", smc_tel)
            assert "· 0 selected" not in smc_tel, f"Expected >0 selected sites on Smc6, got: {smc_tel}"

            # 8. Tree-free upload via modal -> verifies compiled veg/tn93 WASM end-to-end!
            print("[8] Testing tree-free FASTA upload (veg/tn93 compiled WASM)...")
            bat_fasta = (DOCS_DIR / "examples" / "bat_oas1.fasta").read_text()
            page.locator("#btn-upload").click()
            page.locator("#upload-fasta-url").fill("")
            page.locator("#upload-tree-url").fill("")
            page.locator("#upload-fasta").fill(bat_fasta)
            page.locator("#upload-tree").fill("")
            page.locator("#btn-run-upload").click()
            wait_for_inference_done(page, timeout_ms=90000)
            tn_tel = page.locator("#telemetry-readout").inner_text()
            print("    Tree-Free TN93 Telemetry:", tn_tel)
            assert "tn93" in tn_tel.lower(), f"Expected veg/tn93 WASM in telemetry, got: {tn_tel}"

            # 8b. Tier 1: GitHub /raw/ URL auto-rewrites to raw.githubusercontent.com (direct CORS, no relay!)
            print("[8b] Testing Tier 1 GitHub /raw/ rewrite -> raw.githubusercontent.com (direct CORS)...")
            page.locator("#btn-upload").click()
            page.locator("#upload-fasta").fill("")
            page.locator("#upload-tree").fill("")
            gh_raw_url = "https://github.com/veg/HyphAeon/raw/main/examples/bat_oas1.fasta"
            page.locator("#upload-fasta-url").fill(gh_raw_url)
            page.locator("#upload-tree-url").fill("")
            page.locator("#btn-fetch-urls").click()
            page.wait_for_function(
                "() => (document.getElementById('upload-url-status')?.textContent || '').includes('Fetched bat_oas1.fasta')",
                timeout=20000,
            )
            gh_status = page.locator("#upload-url-status").inner_text()
            print("    GitHub /raw/ Status:", gh_status)
            assert "direct CORS raw endpoint" in gh_status and "relay" not in gh_status.lower(), f"Expected direct rewrite without relay, got: {gh_status}"

            # 8c. Tier 3: Real second-port non-CORS origin triggers explicit CORS diagnostic card
            print("[8c] Testing Tier 3 diagnostic card on second-port non-CORS HTTP server...")
            nocors_httpd, nocors_port = start_server()
            try:
                nocors_url = f"http://127.0.0.1:{nocors_port}/examples/Smc6.fasta"
                page.locator("#upload-fasta-url").fill(nocors_url)
                page.locator("#upload-tree-url").fill("")
                page.locator("#btn-fetch-urls").click()
                page.wait_for_selector("#btn-retry-cors-relay", timeout=10000)
                page.wait_for_selector("#btn-open-download", timeout=10000)
                page.wait_for_selector("#btn-copy-curl", timeout=10000)
                page.wait_for_selector("#btn-focus-paste", timeout=10000)
                cors_text = page.locator("#upload-cors-helper").inner_text()
                print("    Tier 3 CORS Diagnostic Card:", cors_text.replace("\n", " | "))
                assert f"CORS Blocked by http://127.0.0.1:{nocors_port}" in cors_text
                assert "curl -fsSL" in cors_text and "relay.slkp.info" in cors_text
                page.screenshot(path=str(SHOT_DIR / "09_upload_cors_helper.png"), full_page=False)
            finally:
                nocors_httpd.shutdown()

            # 8d. Tier 2: Live opt-in relay.slkp.info HTTPS fetch + full dataset inference!
            print("[8d] Testing Tier 2 live opt-in CORS relay (https://relay.slkp.info)...")
            live_target = "https://raw.githubusercontent.com/veg/HyphAeon/main/examples/Smc6.fasta"
            # Force direct fetch to fail so browser executes the real live relay.slkp.info path
            page.route(live_target, lambda route: route.abort("failed"))
            page.locator("#upload-fasta").fill("")
            page.locator("#upload-tree").fill("")
            page.locator("#upload-fasta-url").fill(live_target)
            page.locator("#upload-tree-url").fill("")
            # Uncheck opt-in first to confirm direct fetch shows diagnostic card, then click Retry via Opt-In CORS Relay
            if page.locator("#upload-use-relay").is_checked():
                page.locator("#upload-use-relay").uncheck()
            page.locator("#btn-fetch-urls").click()
            page.wait_for_selector("#btn-retry-cors-relay", timeout=10000)
            page.locator("#btn-retry-cors-relay").click()
            page.wait_for_function(
                "() => (document.getElementById('upload-url-status')?.textContent || '').includes('Fetched Smc6.fasta')",
                timeout=30000,
            )
            relay_status = page.locator("#upload-url-status").inner_text()
            print("    Live Relay Status:", relay_status)
            assert "✓ Fetched Smc6.fasta (65.5 KB)" in relay_status and "relay.slkp.info" in relay_status
            page.unroute(live_target)
            page.screenshot(path=str(SHOT_DIR / "08_upload_remote_url_modal.png"), full_page=False)
            page.locator("#btn-run-upload").click()
            wait_for_inference_done(page, timeout_ms=90000)
            rem_tel = page.locator("#telemetry-readout").inner_text()
            print("    Live Relayed Inference Telemetry:", rem_tel)
            assert "1097 codons" in rem_tel, f"Expected Smc6 1097 codons from live relay, got: {rem_tel}"

            # 9. Direct URL ?mode=pro load check
            print("[9] Direct ?mode=pro load check...")
            page.goto(f"{base_url}?mode=pro", wait_until="domcontentloaded")
            wait_for_inference_done(page, timeout_ms=90000)
            assert page.evaluate("document.body.classList.contains('mode-pro')")

            browser.close()

        if errors:
            print("\nFAILURES DETECTED:")
            for e in errors:
                print("  ", e)
            raise SystemExit(1)

        print("\nALL E2E CHECKS PASSED WITH ZERO CONSOLE/PAGE ERRORS!")
        print("Screenshots saved in:", SHOT_DIR)
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
