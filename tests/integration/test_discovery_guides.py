"""Exercise the anonymous reader's path through a public Hugging Face Space."""

import os
import re

import pytest

playwright = pytest.importorskip("playwright.sync_api")
URL = os.environ.get("ALPHANOVO_SPACE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="Set ALPHANOVO_SPACE_URL to the public Hub viewer")


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as driver:
        chrome = driver.chromium.launch(channel="chrome", args=["--test-third-party-cookie-phaseout"])
        yield chrome
        chrome.close()


@pytest.fixture
def viewer(browser):
    with browser.new_context() as session:
        page = session.new_page()
        page.goto(URL, wait_until="domcontentloaded")
        yield page, page.frame_locator('iframe[src*=".hf.space"]')


def test_saved_spectra_and_inference_are_distinct(viewer):
    page, app = viewer
    with page.expect_popup() as popup:
        app.locator(".hero").get_by_role("link", name="Try AlphaNovo in Colab").click()
    playwright.expect(popup.value).to_have_url(
        re.compile(r"https://colab\.research\.google\.com/.*/demo/AlphaNovo\.ipynb")
    )
    app.get_by_role("link", name="Explore saved predictions").click()
    playwright.expect(app.get_by_role("heading", name="Saved predictions")).to_be_visible()
    playwright.expect(app.locator("#infer")).to_be_hidden()


def test_back_preserves_selected_spectrum(viewer):
    page, app = viewer
    app.get_by_role("link", name="Explore saved predictions").click()
    app.get_by_role("button", name="Unlabeled run").click()
    app.locator("#rows tr").filter(has_text="49520").click()
    app.locator("#story").click()
    playwright.expect(app.locator("#misses")).to_be_visible()
    page.evaluate("history.back()")
    playwright.expect(app.locator("#precursor")).to_contain_text("Scan 49520")


def test_study_links_leave_the_guide_available(viewer):
    page, app = viewer
    app.get_by_role("link", name="Analyze the muscle biopsies").click()
    playwright.expect(app.get_by_role("heading", level=1)).to_have_text("What did the published search miss?")
    playwright.expect(app.locator("article > section").first).to_have_id("discovery")
    playwright.expect(app.locator("#discovery > h2")).to_have_text("Find the peptides MaxQuant did not report")
    playwright.expect(app.locator("#discovery > #command")).to_contain_text("--search data/peptides.txt")
    playwright.expect(app.locator('[data-result="new"]')).to_contain_text("Found elsewhere")
    playwright.expect(app.locator('[data-result="shared"]')).to_contain_text("41 in both astronauts")
    playwright.expect(app.locator("#menu")).to_have_attribute("aria-expanded", "true")
    app.get_by_role("searchbox", name="Search guides").fill("shared human")
    app.get_by_role("link", name="Shared human peptides").click()
    playwright.expect(app.locator("#additional")).to_be_in_viewport()
    playwright.expect(app.locator("#discovery + #sequence .tau-map")).to_be_visible()
    app.locator(".tau-links").get_by_text("Inspect the spectra").click()
    playwright.expect(app.locator("#fragments .recordings")).to_be_visible()
    with page.expect_popup() as popup:
        app.locator("#guides").get_by_role("link", name="discover command").click()
    playwright.expect(popup.value).to_have_url(re.compile(r"https://github\.com/MannLabs/alphanovo/"))
    playwright.expect(app.locator("#tau-peptide")).to_be_visible()
