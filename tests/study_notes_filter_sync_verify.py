"""Keep a notes query focused while another tab changes matching records."""
import json,traceback
import study_ui_verify as t
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=str(t.BROWSER),headless=True)
    ctx=t.context(browser);a=ctx.new_page();b=ctx.new_page()
    try:
        t.lesson(a);a.locator('#lesson-note').fill('既有筆記');a.wait_for_timeout(500);t.go(b,'#/notes')
        b.locator('#notes-query').fill('外頁新增');before=b.locator('#notes-count').inner_text()
        a.locator('#lesson-note').fill('外頁新增：同步內容');a.wait_for_timeout(700)
        filtered=b.locator('#notes-count').inner_text();focused=b.locator('#notes-query').evaluate('(x)=>document.activeElement===x')
        t.record('cross-tab-filtered-notes-focused-sync','1 則' in filtered and focused and b.locator('#notes-query').input_value()=='外頁新增',before=before,after=filtered,queryFocused=focused,stored=t.state(b).get('notes',{}).get('ml-problem'))
        b.locator('#main h1').click();b.wait_for_timeout(500)
        after_blur=b.locator('#notes-count').inner_text()
        t.record('cross-tab-filtered-notes-after-blur','1 則' in after_blur,after=after_blur)
        t.snap(b,'cross-tab-notes-filter')
    except Exception as e:t.record('filtered-notes-sync-exception',False,error=str(e),trace=traceback.format_exc())
    t.record('filtered-notes-page-errors',not t.ERRORS,errors=t.ERRORS)
    ctx.close();browser.close()
destination=t.ART/'results-notes-filter-cross-tab.json'
destination.write_text(json.dumps(t.RESULTS,ensure_ascii=False,indent=2),encoding='utf-8')
print('RESULT_FILE',destination,flush=True)

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in t.RESULTS) else 1)
