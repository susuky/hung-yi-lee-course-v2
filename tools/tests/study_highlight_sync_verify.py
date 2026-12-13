"""Cross-tab highlight creation and deletion, isolated browser context."""
import json,traceback
import study_ui_verify as t
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=str(t.BROWSER),headless=True)
    ctx=t.context(browser);a=ctx.new_page();b=ctx.new_page()
    try:
        t.lesson(a);t.lesson(b)
        selected=a.evaluate("""() => {
            const el=document.querySelector('.section-content p');
            const walker=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);let node;
            while((node=walker.nextNode())&&!node.textContent.trim()){}
            const range=document.createRange();range.setStart(node,0);range.setEnd(node,Math.min(18,node.length));
            getSelection().removeAllRanges();getSelection().addRange(range);
            return {section:el.closest('section').dataset.section,text:getSelection().toString()};
        }""")
        a.locator('#save-highlight').wait_for(state='visible');a.locator('#save-highlight').click();a.wait_for_timeout(700)
        key='ml-problem::'+selected['section'];stored=t.state(b).get('highlights',{}).get(key,[])
        a_count=a.locator('mark.saved-highlight').count();b_count=b.locator('mark.saved-highlight').count()
        t.record('cross-tab-highlight-add-visible',b_count==a_count and b_count>0,a_count=a_count,b_count=b_count,stored=stored,selection=selected)
        restored=b.locator('mark.saved-highlight').count()
        t.go(a,'#/notes');a.locator('[data-remove-quote]').first.click();a.wait_for_timeout(700)
        remaining=b.locator('mark.saved-highlight').count();deleted=t.state(b).get('highlights',{}).get(key,[])
        t.record('cross-tab-highlight-delete-visible',remaining==0,before_delete_same_dom=restored,remaining=remaining,stored=deleted)
        t.snap(b,'cross-tab-highlight-deleted-reader')
        b.reload();b.locator('#unit-select').wait_for()
        t.record('cross-tab-highlight-delete-durable',b.locator('mark.saved-highlight').count()==0,count=b.locator('mark.saved-highlight').count())
    except Exception as e:t.record('highlight-sync-exception',False,error=str(e),trace=traceback.format_exc())
    t.record('highlight-sync-page-errors',not t.ERRORS,errors=t.ERRORS)
    ctx.close();browser.close()
destination=t.ART/'results-highlight-cross-tab.json'
destination.write_text(json.dumps(t.RESULTS,ensure_ascii=False,indent=2),encoding='utf-8')
print('RESULT_FILE',destination,flush=True)

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in t.RESULTS) else 1)
