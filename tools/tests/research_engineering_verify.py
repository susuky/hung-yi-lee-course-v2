"""Offline regression for lazy pages and the research-engineering learning path."""
import json
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / ".qa" / "deps"))
from playwright.sync_api import sync_playwright, expect

ids = [
    "research-problem-contract", "research-split-stress-tests",
    "research-uncertainty-and-selection", "agent-research", "research-path-dependence",
    "research-numerical-stability", "research-roofline-and-serving",
    "research-calibration-and-routing", "research-capstone",
]
base = (ROOT / "index.html").as_uri()
def lesson(id):
    return base + "#/lesson/" + id + "?route=research-engineering"

with sync_playwright() as p:
    paths = [Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
             Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")]
    browser = p.chromium.launch(executable_path=str(next(x for x in paths if x.exists())), headless=True)
    context = browser.new_context(viewport={"width": 1440, "height": 900}, offline=True)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(base)
    expect(page.locator("#main h1")).to_be_visible(timeout=30000)
    assert page.evaluate("window.LESSONS.length") >= 694
    assert page.evaluate("window.LESSONS.filter(l => l.sections).length <= 1 && window.LESSONS.every(l => !l.searchText)")
    assert not page.evaluate("Boolean(window.CATALOG || window.PRODUCTION)")
    assert not page.evaluate("Boolean(window.LESSON_SEARCH)")
    page.goto(base + "#/map")
    expect(page.locator('a[href="#/route/research-engineering"]')).to_be_visible()
    page.locator('a[href="#/route/research-engineering"]').click()
    expect(page.locator("#main h1")).to_contain_text("研究與工程實戰")
    for i, id in enumerate(ids):
        page.goto(lesson(id))
        expected_title = page.evaluate("(id) => window.LESSONS.find(l => l.id === id).title", id)
        expect(page.locator(".reader h1")).to_have_text(expected_title, timeout=20000)
        data = page.evaluate("(id) => window.LESSONS.find(l => l.id === id)", id)
        assert data.get("sections"), id
        assert page.locator(".reader h1").inner_text() == data["title"], id
        if id.startswith("research-"):
            assert page.locator(".quiz").count() == 5, id
            expect(page.locator(".reading-meta")).to_contain_text("原創延伸講義")
            assert page.locator(".katex-error").count() == 0, id
        if i < len(ids)-1:
            expect(page.locator(".lesson-pager a.next")).to_have_attribute("href", "#/lesson/"+ids[i+1]+"?route=research-engineering")
        else:
            assert page.locator(".lesson-pager a.next").count() == 0
        for lab in page.locator("[data-lab^=research-]").all():
            assert lab.get_attribute("data-mounted") == "true"
            control = lab.locator("input").first
            old = lab.locator(".lab-result").inner_text()
            control.evaluate("(el) => { el.value=el.max; el.dispatchEvent(new Event('input',{bubbles:true})); }")
            assert lab.locator(".lab-result").inner_text() != old
        print("PASS", id, flush=True)
    # Check known numeric examples and the two boundary cases.
    def set_field(lab, field, value):
        lab.locator('[data-field="'+field+'"]').evaluate(
            "(el, value) => { el.value=value; el.dispatchEvent(new Event('input',{bubbles:true})); }",
            str(value))

    page.goto(lesson("research-split-stress-tests"))
    split_lab = page.locator('[data-lab=research-split]')
    expect(split_lab).to_have_attribute("data-mounted", "true")
    expect(split_lab.locator(".lab-result")).to_contain_text("最後合法訓練日 25")
    set_field(split_lab, "v", 10)
    set_field(split_lab, "h", 10)
    expect(split_lab.locator(".lab-result")).to_contain_text("無可用訓練日")
    assert all(int(day) >= 0 for day in split_lab.locator("tbody td:first-child").all_text_contents())
    assert "訓練" not in split_lab.locator("tbody").inner_text()

    page.goto(lesson("research-uncertainty-and-selection"))
    paired_lab = page.locator('[data-lab=research-paired]')
    expect(paired_lab).to_have_attribute("data-mounted", "true")
    expect(paired_lab.locator(".lab-result")).to_contain_text("正確率差 5.0%")
    set_field(paired_lab, "wins", 0)
    set_field(paired_lab, "losses", 0)
    expect(paired_lab.locator(".lab-result")).to_contain_text("正確率差 0.0%")
    expect(paired_lab.locator(".lab-result")).to_contain_text("沒有不一致配對")
    assert "95%" not in paired_lab.locator(".lab-result").inner_text()

    page.goto(lesson("research-roofline-and-serving"))
    roofline_lab = page.locator('[data-lab=research-roofline]')
    expect(roofline_lab).to_have_attribute("data-mounted", "true")
    expect(roofline_lab.locator(".lab-result")).to_contain_text("時間下界 2.00 ms")
    set_field(roofline_lab, "f", 1000)
    expect(roofline_lab.locator(".lab-result")).to_contain_text("時間下界 10.00 ms")
    print("PASS lab numeric examples and zero-disagreement / empty-training boundaries", flush=True)

    # Check old lesson body and preserved notes on a fresh page.
    page.goto(base + "#/lesson/attention-basics")
    expect(page.locator(".reader h1")).to_have_text(page.evaluate("window.LESSONS.find(l => l.id === 'attention-basics').title"), timeout=20000)
    assert page.locator(".reader section").count() > 2
    page.locator("#lesson-note").fill("offline regression note")
    page.goto(base + "#/map")
    page.goto(base + "#/lesson/attention-basics")
    expect(page.locator("#lesson-note")).to_have_value("offline regression note")
    page.goto(base + "#/search?q=" + quote("Roofline"))
    expect(page.locator(".result-count")).to_be_visible(timeout=30000)
    expect(page.locator("#main a[href*='research-roofline-and-serving']").first).to_be_visible()
    assert not page.evaluate("Boolean(window.LESSON_SEARCH)")
    assert page.evaluate("typeof window.LectureSearch.search === \"function\"")
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(lesson("research-roofline-and-serving"))
    expect(page.locator("[data-lab=research-roofline]")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
    assert not errors, errors
    print("PASS file:// offline navigation, search, old lesson, notes, route ordering, labs, mobile, JS errors")
    context.close()
    browser.close()
